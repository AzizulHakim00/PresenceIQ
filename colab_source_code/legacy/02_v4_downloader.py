# =============================================================================
# PRESENCEIQ | AIRC-SMARTCLASS | V4 DIRECT COLAB DOWNLOADER + ARCHIVE AUDIT
# ONE CELL | GOOGLE DRIVE | ASYNC PLAYWRIGHT | SAFE FALLBACK | RE-RUN SAFE
#
# Download strategy:
#   1) Open the official Mendeley landing page in async Playwright.
#   2) Wait for the real "Download All" control.
#   3) Capture its download URL, then cancel the browser's first transfer.
#   4) Try one HTTP transfer with Range resume (if the server supports it).
#   5) If direct HTTP fails, click Download All again and use Playwright's
#      browser-managed download directly into Google Drive.
#
# Resume guarantee:
#   - HTTP transfer: resumable when Mendeley's server supports byte ranges.
#   - Browser fallback: re-starts if interrupted; Playwright does not expose
#     a reliable cross-session resume mechanism for browser-managed downloads.
#
# No model training or extraction is performed by this cell.
# =============================================================================

# ------------------------------ EDIT SETTINGS --------------------------------
MODE = "download_audit"               # "download_audit" or "audit_only"
PARTS = ["part1"]                     # Later: ["part1", "part2", "part3"]
MAX_GB_PER_PART = 8                   # Safety cap; set None to disable
PAGE_TIMEOUT_SECONDS = 120
CONTROL_WAIT_SECONDS = 75
DOWNLOAD_TIMEOUT_SECONDS = 300
HTTP_RETRIES = 3
PRINT_FILE_LIMIT = 100
OVERWRITE_VALID_ZIP = False
HEADLESS = True
SAVE_DEBUG_FILES = True

PAGES = {
    "part1": "https://data.mendeley.com/datasets/5zp8d2wk7b/1",
    "part2": "https://data.mendeley.com/datasets/fw5hs57z78/1",
    "part3": "https://data.mendeley.com/datasets/kk93h9zzbc/1",
}

# ------------------------------ IMPORTS / DRIVE -------------------------------
import asyncio
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from google.colab import drive
drive.mount("/content/drive", force_remount=False)

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
DOWNLOADS = ROOT / "downloads"
REPORTS = ROOT / "reports"
DEBUG = REPORTS / "debug"
LOCAL_TMP = Path("/content/presenceiq_v4_tmp")

for folder in (ROOT, DOWNLOADS, REPORTS, DEBUG, LOCAL_TMP):
    folder.mkdir(parents=True, exist_ok=True)

def log(*items):
    print(*items, flush=True)

def pretty_size(value):
    if value is None:
        return "unknown"
    value = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024

LIMIT_BYTES = None if MAX_GB_PER_PART is None else int(MAX_GB_PER_PART * 1024**3)

# ------------------------------ DEPENDENCIES ----------------------------------
def ensure_import(package_name, import_name=None):
    import_name = import_name or package_name
    try:
        return __import__(import_name)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", package_name]
        )
        return __import__(import_name)

ensure_import("requests")
try:
    from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "playwright"]
    )
    from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError

import requests

# ------------------------------ FILE HELPERS ----------------------------------
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def zip_is_valid(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False, "missing_or_empty"
    if not zipfile.is_zipfile(path):
        return False, "not_a_zip"
    try:
        with zipfile.ZipFile(path, "r") as archive:
            bad_member = archive.testzip()
        return (bad_member is None,
                "passed" if bad_member is None else f"corrupt_member:{bad_member}")
    except Exception as exc:
        return False, f"zip_error:{exc}"

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

async def save_debug(page, part, error):
    if not SAVE_DEBUG_FILES:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    try:
        (DEBUG / f"{part}_{stamp}_error.txt").write_text(
            traceback.format_exc() + "\n" + repr(error), encoding="utf-8"
        )
    except Exception:
        pass
    try:
        (DEBUG / f"{part}_{stamp}_page.html").write_text(
            await page.content(), encoding="utf-8"
        )
    except Exception:
        pass
    try:
        body = await page.locator("body").inner_text(timeout=8000)
        (DEBUG / f"{part}_{stamp}_body.txt").write_text(body[:20000], encoding="utf-8")
    except Exception:
        pass
    try:
        await page.screenshot(
            path=str(DEBUG / f"{part}_{stamp}_page.png"),
            full_page=True,
            timeout=30000
        )
    except Exception:
        pass
    log(f"    Diagnostics saved under: {DEBUG}")

# ------------------------------ HTTP RESUME -----------------------------------
def make_requests_session(playwright_cookies, referer):
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120 Safari/537.36"
        ),
        "Referer": referer,
        "Accept": "*/*",
    })
    # Preserve cookie scope instead of flattening all cookies into one dict.
    for cookie in playwright_cookies or []:
        try:
            session.cookies.set(
                cookie["name"],
                cookie["value"],
                domain=cookie.get("domain") or None,
                path=cookie.get("path") or "/",
                secure=bool(cookie.get("secure", False)),
            )
        except Exception:
            continue
    return session

def http_download_resumable(url, destination, playwright_cookies, referer):
    """
    Download to .part and resume with Range when supported.
    A completed file is promoted to destination only after ZIP validation.
    """
    destination = Path(destination)
    partial = Path(str(destination) + ".part")
    session = make_requests_session(playwright_cookies, referer)
    last_error = None

    # If a previous run completed the ZIP but stopped before rename, recover it.
    if partial.exists():
        ok, _ = zip_is_valid(partial)
        if ok:
            partial.replace(destination)
            return partial.stat().st_size if partial.exists() else destination.stat().st_size

    for attempt in range(1, HTTP_RETRIES + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if LIMIT_BYTES is not None and offset > LIMIT_BYTES:
            raise RuntimeError(
                f"Existing partial ({pretty_size(offset)}) exceeds configured limit "
                f"({pretty_size(LIMIT_BYTES)})."
            )

        headers = {}
        if offset:
            headers["Range"] = f"bytes={offset}-"

        try:
            with session.get(
                url,
                headers=headers,
                stream=True,
                allow_redirects=True,
                timeout=(30, 180),
            ) as response:
                if response.status_code == 416 and partial.exists():
                    ok, reason = zip_is_valid(partial)
                    if ok:
                        partial.replace(destination)
                        return destination.stat().st_size
                    raise RuntimeError(f"HTTP 416 and partial ZIP is invalid: {reason}")

                if response.status_code not in (200, 206):
                    raise RuntimeError(
                        f"HTTP {response.status_code} from {response.url}"
                    )

                if offset and response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise RuntimeError(
                            f"Server returned unexpected Content-Range: {content_range}"
                        )
                    write_mode = "ab"
                elif offset and response.status_code == 200:
                    # Server ignored Range. Restart from byte zero using this response.
                    partial.unlink(missing_ok=True)
                    offset = 0
                    write_mode = "wb"
                elif not offset and response.status_code == 206:
                    raise RuntimeError(
                        "Server returned 206 Partial Content without a Range request."
                    )
                else:
                    write_mode = "wb"

                content_type = response.headers.get("Content-Type", "").lower()
                content_disposition = response.headers.get("Content-Disposition", "").lower()
                if "text/html" in content_type and ".zip" not in content_disposition:
                    raise RuntimeError(
                        "Download URL returned an HTML page, not an archive. "
                        "The URL may require a browser session or may have expired."
                    )

                expected_total = None
                content_range = response.headers.get("Content-Range", "")
                if "/" in content_range:
                    tail = content_range.rsplit("/", 1)[-1]
                    if tail.isdigit():
                        expected_total = int(tail)
                elif response.status_code == 200:
                    content_length = response.headers.get("Content-Length", "")
                    if content_length.isdigit():
                        expected_total = int(content_length)

                if (LIMIT_BYTES is not None and expected_total is not None
                        and expected_total > LIMIT_BYTES):
                    raise RuntimeError(
                        f"Remote archive ({pretty_size(expected_total)}) exceeds "
                        f"MAX_GB_PER_PART={MAX_GB_PER_PART}."
                    )

                received = offset
                with open(partial, write_mode) as output:
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        received += len(chunk)
                        if LIMIT_BYTES is not None and received > LIMIT_BYTES:
                            raise RuntimeError(
                                f"Download exceeded safety limit at {pretty_size(received)}."
                            )
                        output.write(chunk)

                if expected_total is not None and received != expected_total:
                    raise IOError(
                        f"Incomplete transfer: received {received} of {expected_total} bytes."
                    )

            valid, reason = zip_is_valid(partial)
            if not valid:
                # Do not retain a complete non-ZIP response as a resumable archive.
                if expected_total is not None and partial.stat().st_size == expected_total:
                    partial.unlink(missing_ok=True)
                raise RuntimeError(f"HTTP response did not produce a valid ZIP: {reason}")

            partial.replace(destination)
            return destination.stat().st_size

        except Exception as exc:
            last_error = exc
            log(f"    HTTP attempt {attempt}/{HTTP_RETRIES}: {type(exc).__name__}: {exc}")
            if attempt < HTTP_RETRIES:
                time.sleep(min(2 * attempt, 8))

    raise RuntimeError(f"Resumable HTTP transfer failed: {last_error}")

# ------------------------------ PLAYWRIGHT ------------------------------------
async def launch_chromium(playwright):
    options = {
        "headless": HEADLESS,
        "args": ["--no-sandbox", "--disable-dev-shm-usage"],
    }
    try:
        return await playwright.chromium.launch(**options)
    except Exception as first_error:
        log("Chromium launch failed. Installing Playwright Chromium...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "playwright", "install", "chromium"]
            )
            return await playwright.chromium.launch(**options)
        except Exception as second_error:
            log("Basic browser install failed; trying system dependencies...")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "playwright", "install",
                     "--with-deps", "chromium"]
                )
                return await playwright.chromium.launch(**options)
            except Exception as third_error:
                raise RuntimeError(
                    "Chromium could not launch. "
                    f"Initial={first_error!r}; install={second_error!r}; "
                    f"with-deps={third_error!r}"
                )

async def find_download_control(page):
    pattern = re.compile(r"download\s*all", re.I)
    locators = [
        page.get_by_role("button", name=pattern),
        page.get_by_role("link", name=pattern),
        page.get_by_text(pattern),
    ]
    for locator in locators:
        try:
            count = min(await locator.count(), 12)
            for index in range(count):
                candidate = locator.nth(index)
                try:
                    if await candidate.is_visible() and await candidate.is_enabled():
                        return candidate
                except Exception:
                    continue
        except Exception:
            continue
    return None

async def wait_for_download_control(page):
    deadline = time.monotonic() + CONTROL_WAIT_SECONDS
    while time.monotonic() < deadline:
        control = await find_download_control(page)
        if control is not None:
            return control
        await page.wait_for_timeout(1000)
    return None

async def click_for_download(page):
    control = await wait_for_download_control(page)
    if control is None:
        body = ""
        try:
            body = re.sub(r"\s+", " ", await page.locator("body").inner_text(timeout=10000))
        except Exception:
            pass
        raise RuntimeError(
            "Download All did not become visible within "
            f"{CONTROL_WAIT_SECONDS}s. Page title={await page.title()!r}; "
            f"page URL={page.url!r}; body excerpt={body[:1200]!r}"
        )

    async with page.expect_download(
        timeout=DOWNLOAD_TIMEOUT_SECONDS * 1000
    ) as download_info:
        await control.click(timeout=60000)
    return await download_info.value

async def browser_fallback_download(page, page_url, destination):
    """
    Re-open the page and click Download All a second time.
    Save the browser-managed download directly to a Drive staging file.
    """
    await page.goto(
        page_url,
        wait_until="domcontentloaded",
        timeout=PAGE_TIMEOUT_SECONDS * 1000
    )
    await page.wait_for_timeout(3500)
    download = await click_for_download(page)

    staging = Path(str(destination) + ".browser.part")
    staging.unlink(missing_ok=True)
    await download.save_as(str(staging))

    if not staging.exists() or staging.stat().st_size == 0:
        raise RuntimeError("Browser fallback produced an empty file.")

    if LIMIT_BYTES is not None and staging.stat().st_size > LIMIT_BYTES:
        staging.unlink(missing_ok=True)
        raise RuntimeError(
            f"Browser fallback file ({pretty_size(staging.stat().st_size)}) "
            f"exceeds configured limit ({MAX_GB_PER_PART} GB)."
        )

    valid, reason = zip_is_valid(staging)
    if not valid:
        staging.unlink(missing_ok=True)
        raise RuntimeError(f"Browser fallback was not a valid ZIP: {reason}")

    staging.replace(destination)
    return destination.stat().st_size

# ------------------------------ ARCHIVE AUDIT ---------------------------------
def inspect_archive(archive_path):
    rows = []
    counts = {
        "images": 0,
        "videos": 0,
        "annotation_or_metadata": 0,
        "nested_archives": 0,
        "other": 0,
    }
    with zipfile.ZipFile(archive_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP integrity failed at {bad_member}")
        for item in archive.infolist():
            if item.is_dir():
                continue
            suffix = Path(item.filename).suffix.lower()
            if suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                kind = "images"
            elif suffix in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                kind = "videos"
            elif suffix in (".txt", ".xml", ".json", ".csv", ".yaml", ".yml"):
                kind = "annotation_or_metadata"
            elif suffix in (".zip", ".7z", ".tar", ".gz"):
                kind = "nested_archives"
            else:
                kind = "other"
            counts[kind] += 1
            rows.append({
                "archive": str(archive_path),
                "name": item.filename,
                "kind": kind,
                "extension": suffix,
                "size_bytes": item.file_size,
                "compressed_bytes": item.compress_size,
            })
    return rows, counts

# ------------------------------ MAIN WORKFLOW ---------------------------------
async def run_presenceiq():
    if MODE not in ("download_audit", "audit_only"):
        raise ValueError("MODE must be 'download_audit' or 'audit_only'.")
    unknown = [part for part in PARTS if part not in PAGES]
    if unknown:
        raise ValueError(f"Unknown PARTS entries: {unknown}")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": MODE,
        "parts": {},
        "notes": [
            "HTTP download can resume only when the remote server supports Range.",
            "Browser-managed fallback restarts on a later run if interrupted.",
            "This cell audits archives only; it does not extract or train models.",
        ],
    }

    log("=" * 88)
    log("PRESENCEIQ | AIRC-SMARTCLASS V4 DIRECT DOWNLOAD + AUDIT")
    log("MODE:", MODE)
    log("PARTS:", PARTS)
    log("DRIVE:", ROOT)
    log("DOWNLOADS:", DOWNLOADS)
    log("=" * 88)

    if MODE == "download_audit":
        async with async_playwright() as playwright:
            browser = await launch_chromium(playwright)
            try:
                context = await browser.new_context(
                    accept_downloads=True,
                    viewport={"width": 1440, "height": 1000},
                    user_agent=(
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/120 Safari/537.36"
                    ),
                )
                page = await context.new_page()
                page.set_default_timeout(45000)
                page.set_default_navigation_timeout(PAGE_TIMEOUT_SECONDS * 1000)

                for part in PARTS:
                    page_url = PAGES[part]
                    part_dir = DOWNLOADS / part
                    part_dir.mkdir(parents=True, exist_ok=True)
                    destination = part_dir / f"{part}.zip"

                    if destination.exists() and not OVERWRITE_VALID_ZIP:
                        valid, reason = zip_is_valid(destination)
                        if valid:
                            log(
                                f"[{part}] Existing valid ZIP; skipping: "
                                f"{destination} ({pretty_size(destination.stat().st_size)})"
                            )
                            report["parts"][part] = {
                                "status": "already_valid",
                                "path": str(destination),
                                "size_bytes": destination.stat().st_size,
                                "zip_validation": reason,
                            }
                            continue
                        log(f"[{part}] Existing ZIP is invalid ({reason}); preserving it.")
                        backup = destination.with_name(
                            destination.name + ".invalid_" +
                            datetime.now().strftime("%Y%m%d_%H%M%S")
                        )
                        destination.replace(backup)

                    log(f"\n[{part}] Opening official Mendeley page: {page_url}")
                    try:
                        response = await page.goto(
                            page_url,
                            wait_until="domcontentloaded",
                            timeout=PAGE_TIMEOUT_SECONDS * 1000
                        )
                        log(
                            f"[{part}] Landing page status:",
                            response.status if response else "unknown"
                        )
                        log(f"[{part}] Page title:", await page.title())

                        # Wait for the real UI control instead of a fixed short sleep.
                        download = await click_for_download(page)
                        download_url = download.url
                        suggested_name = download.suggested_filename
                        log(
                            f"[{part}] Download control worked. "
                            f"Suggested file={suggested_name!r}; "
                            f"download host={urlparse(download_url).netloc!r}"
                        )

                        # Cancel Playwright's first transfer before trying HTTP,
                        # preventing two copies of the same archive downloading.
                        try:
                            await download.cancel()
                            log(f"[{part}] Cancelled browser's initial transfer; trying one HTTP transfer.")
                        except Exception as cancel_error:
                            log(f"[{part}] Could not cancel initial transfer: {cancel_error}")

                        try:
                            cookies = await context.cookies()
                            byte_count = await asyncio.to_thread(
                                http_download_resumable,
                                download_url,
                                destination,
                                cookies,
                                page_url,
                            )
                            log(
                                f"[{part}] HTTP transfer succeeded: "
                                f"{pretty_size(byte_count)}"
                            )
                            method = "http_range_or_full"
                        except Exception as http_error:
                            log(f"[{part}] HTTP transfer unavailable: {http_error}")
                            log(f"[{part}] Retrying Download All using browser-managed fallback.")
                            # Do not leave a stale HTTP partial beside a completed
                            # browser fallback archive. Keep it only if fallback fails.
                            byte_count = await browser_fallback_download(
                                page, page_url, destination
                            )
                            method = "playwright_browser_fallback"
                            Path(str(destination) + ".part").unlink(missing_ok=True)
                            log(
                                f"[{part}] Browser fallback succeeded: "
                                f"{pretty_size(byte_count)}"
                            )

                        valid, validation = zip_is_valid(destination)
                        if not valid:
                            raise RuntimeError(
                                f"Final archive validation failed: {validation}"
                            )

                        report["parts"][part] = {
                            "status": "downloaded",
                            "method": method,
                            "page": page_url,
                            "download_host": urlparse(download_url).netloc,
                            "path": str(destination),
                            "size_bytes": destination.stat().st_size,
                            "sha256": sha256_file(destination),
                            "zip_validation": validation,
                        }
                        log(
                            f"[{part}] SUCCESS: {destination} "
                            f"({pretty_size(destination.stat().st_size)})"
                        )

                    except Exception as exc:
                        log(f"[{part}] FAILED: {type(exc).__name__}: {exc}")
                        report["parts"][part] = {
                            "status": "failed",
                            "page": page_url,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                        await save_debug(page, part, exc)

                await context.close()
            finally:
                await browser.close()

    # Audit every valid ZIP already present in the project downloads folder.
    archives = sorted(DOWNLOADS.rglob("*.zip"))
    all_rows = []
    report["archive_summaries"] = []

    log("\n" + "=" * 88)
    log("ARCHIVE CONTENT AUDIT")
    log("ZIP archives found:", len(archives))

    for archive_path in archives:
        valid, validation = zip_is_valid(archive_path)
        if not valid:
            log(f"  INVALID: {archive_path} ({validation})")
            continue

        try:
            rows, counts = inspect_archive(archive_path)
            all_rows.extend(rows)
            summary = {
                "archive": str(archive_path),
                "size_bytes": archive_path.stat().st_size,
                "sha256": sha256_file(archive_path),
                "entry_count": len(rows),
                "type_counts": counts,
                "zip_validation": "passed",
            }
            report["archive_summaries"].append(summary)
            log(
                f"\n{archive_path.name}: {pretty_size(archive_path.stat().st_size)}; "
                f"{len(rows)} entries; {counts}"
            )
            for row in rows[:PRINT_FILE_LIMIT]:
                log(
                    f"  [{row['kind']}] {row['name']} "
                    f"({pretty_size(row['size_bytes'])})"
                )
            if len(rows) > PRINT_FILE_LIMIT:
                log(f"  ... {len(rows) - PRINT_FILE_LIMIT} more entries saved in CSV.")
        except Exception as exc:
            log(f"  AUDIT ERROR: {archive_path}: {exc}")
            report.setdefault("archive_errors", []).append({
                "archive": str(archive_path),
                "error": str(exc),
            })

    csv_path = REPORTS / "airc_v4_archive_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "archive", "name", "kind", "extension",
            "size_bytes", "compressed_bytes"
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    report["archives_found"] = len(archives)
    report["archive_entries"] = len(all_rows)
    report["inventory_csv"] = str(csv_path)
    report["debug_folder"] = str(DEBUG)

    json_path = REPORTS / "airc_v4_download_audit.json"
    write_json(json_path, report)

    log("\n" + "=" * 88)
    log("FINAL SUMMARY")
    log("Archives found:", len(archives))
    log("Valid archive entries inventoried:", len(all_rows))
    log("JSON report:", json_path)
    log("CSV inventory:", csv_path)
    log("Debug folder:", DEBUG)
    if not archives:
        log("No ZIP archive is available yet. Read the [part1] FAILED message above.")
        log("If Mendeley requires authentication or blocks automation, the debug files will show the page response.")
    else:
        log("Archive audit completed. No extraction, split, or model training was performed.")
    log("=" * 88)

# Colab/Jupyter already has a running event loop: use top-level await.
await run_presenceiq()
