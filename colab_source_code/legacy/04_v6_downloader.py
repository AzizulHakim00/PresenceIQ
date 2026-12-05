# =============================================================================
# PRESENCEIQ | AIRC-SMARTCLASS | V6 DIRECT URL DOWNLOADER + ARCHIVE AUDIT
# ONE CELL | GOOGLE DRIVE | FIXES V5 HREF FAILURE + DEBUG WARNING
#
# Evidence-based Part 1 fallback:
# V4's actual Colab output exposed this exact anchor:
#   <a id="download-all" href="/public-api/zip/5zp8d2wk7b/download/1">
# V6 uses that observed endpoint if page HTML/DOM does not expose href.
#
# V6:
# - Never clicks Download All; OneTrust overlay cannot intercept the request.
# - Waits for a non-empty href in the browser DOM before reading it.
# - Uses the previously observed Part 1 endpoint as a grounded fallback.
# - If public HTTP is denied, obtains browser cookies and retries once.
# - Streams to Drive with HTTP Range resume where supported.
# - Keeps incomplete .part files for later resume.
# - Fixes debug saving: synchronous file writer, no un-awaited coroutine.
# - 12 GB configurable archive cap (Mendeley displayed Part 1: 9.31 GB).
# - ZIP structure check, SHA-256, CSV/JSON inventory.
#
# No extraction, dataset split, or model training is performed.
# =============================================================================

# ------------------------------ EDITABLE SETTINGS -----------------------------
MODE = "download_audit"                  # "download_audit" or "audit_only"
PARTS = ["part1"]                        # Start with Part 1 only
MAX_GB_PER_PART = 12                     # User confirmed Drive has sufficient space
HTTP_RETRIES = 4
CONNECT_TIMEOUT = 40
READ_TIMEOUT = 240
CHUNK_MB = 8
OVERWRITE_VALID_ZIP = False
FULL_ZIP_CRC_TEST = False                # Enable for full member CRC verification
PRINT_FILE_LIMIT = 120
SAVE_DEBUG_FILES = True

DATASETS = {
    "part1": "https://data.mendeley.com/datasets/5zp8d2wk7b/1",
    "part2": "https://data.mendeley.com/datasets/fw5hs57z78/1",
    "part3": "https://data.mendeley.com/datasets/kk93h9zzbc/1",
}

# This Part 1 path is copied from the user's successful V4 DOM inspection.
# Do not infer paths for Part 2/3; those must be read from their own pages.
OBSERVED_DOWNLOAD_HREFS = {
    "part1": "/public-api/zip/5zp8d2wk7b/download/1",
}

# ------------------------------ GOOGLE DRIVE ----------------------------------
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
from datetime import datetime, timezone
import os, re, sys, json, csv, time, hashlib, shutil, subprocess, traceback, zipfile

ROOT = Path("/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS")
DOWNLOADS = ROOT / "downloads"
REPORTS = ROOT / "reports"
DEBUG = REPORTS / "debug"
for folder in (ROOT, DOWNLOADS, REPORTS, DEBUG):
    folder.mkdir(parents=True, exist_ok=True)

def log(*items):
    print(*items, flush=True)

def pretty_size(n):
    if n is None:
        return "unknown"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024

LIMIT_BYTES = None if MAX_GB_PER_PART is None else int(MAX_GB_PER_PART * 1024**3)

# ------------------------------ DEPENDENCIES ----------------------------------
try:
    import requests
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "requests"])
    import requests

BASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# ------------------------------ HTML PARSER ------------------------------------
class DownloadLinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = None
        self.text_parts = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag.lower() == "a" and attrs.get("id") == "download-all":
            self.href = attrs.get("href")
            self.inside = True

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self.inside:
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.text_parts.append(data)

    @property
    def label(self):
        return " ".join(" ".join(self.text_parts).split())

def extract_download_link(html):
    parser = DownloadLinkParser()
    parser.feed(html or "")
    return parser.href, parser.label

def parse_human_size(text):
    if not text:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB)\b", text, re.I)
    if not match:
        return None
    unit = match.group(2).upper()
    factor = {
        "B": 1, "KB": 1024, "MB": 1024**2,
        "GB": 1024**3, "TB": 1024**4
    }[unit]
    return int(float(match.group(1)) * factor)

# ------------------------------ SESSION / DEBUG -------------------------------
def make_session(cookies=None, referer=None):
    session = requests.Session()
    session.headers.update({
        "User-Agent": BASE_HEADERS["User-Agent"],
        "Accept": "*/*",
        "Referer": referer or "https://data.mendeley.com/",
    })
    for cookie in cookies or []:
        try:
            session.cookies.set(
                cookie["name"], cookie["value"],
                domain=cookie.get("domain") or None,
                path=cookie.get("path") or "/",
                secure=bool(cookie.get("secure", False)),
            )
        except Exception:
            pass
    return session

def save_debug(part, label, html="", details=""):
    """Synchronous writer; never returns a coroutine."""
    if not SAVE_DEBUG_FILES:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if html:
        path = DEBUG / f"{part}_{stamp}_{label}.html"
        try:
            path.write_text(html, encoding="utf-8")
            log("    Saved debug HTML:", path)
        except Exception as exc:
            log("    Could not save debug HTML:", repr(exc))
    if details:
        path = DEBUG / f"{part}_{stamp}_{label}.txt"
        try:
            path.write_text(str(details), encoding="utf-8")
            log("    Saved debug details:", path)
        except Exception as exc:
            log("    Could not save debug details:", repr(exc))

def fetch_landing_page(page_url):
    session = make_session(referer="https://data.mendeley.com/")
    response = session.get(
        page_url, headers=BASE_HEADERS,
        timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
    )
    response.raise_for_status()
    href, label = extract_download_link(response.text)
    title_match = re.search(
        r"<title[^>]*>(.*?)</title>", response.text, flags=re.I | re.S
    )
    title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else ""
    return session, response, href, label, title

# ------------------------------ ASYNC BROWSER COOKIE FALLBACK ------------------
async def get_browser_link_and_cookies(page_url, part):
    """
    Async Playwright is used only to read DOM href and cookies.
    It never clicks Download All, so OneTrust's pointer overlay is irrelevant.
    Waits for href to become non-empty (not merely for element attachment).
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "playwright"]
        )
        from playwright.async_api import async_playwright

    async with async_playwright() as p:
        try:
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"]
            )
        except Exception as first_error:
            log("    Chromium launch failed; installing browser:", repr(first_error))
            subprocess.check_call(
                [sys.executable, "-m", "playwright", "install", "chromium"]
            )
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"]
            )

        try:
            context = await browser.new_context(
                user_agent=BASE_HEADERS["User-Agent"]
            )
            page = await context.new_page()
            await page.goto(
                page_url, wait_until="domcontentloaded", timeout=120000
            )
            # The V4 page rendered the anchor after the initial document load.
            await page.wait_for_timeout(5000)

            try:
                await page.wait_for_function(
                    """() => {
                        const a = document.querySelector('#download-all');
                        return !!(a && a.getAttribute('href') &&
                                  a.getAttribute('href').trim().length > 0);
                    }""",
                    timeout=45000
                )
            except Exception as wait_error:
                log("    Browser did not expose a non-empty href in time:",
                    repr(wait_error))

            href = await page.locator("#download-all").get_attribute("href") \
                if await page.locator("#download-all").count() else None
            label = await page.locator("#download-all").inner_text() \
                if await page.locator("#download-all").count() else ""
            cookies = await context.cookies()
            html = await page.content()
            title = await page.title()

            # If selector is absent, inspect all anchors whose text resembles Download All.
            if not href:
                try:
                    candidates = await page.locator("a").evaluate_all(
                        """els => els.map(a => ({
                            text: (a.innerText || '').trim(),
                            href: a.getAttribute('href'),
                            id: a.id
                        })).filter(x => /download\\s*all/i.test(x.text))"""
                    )
                    log("    Download-like anchors found:", candidates[:10])
                    for item in candidates:
                        if item.get("href"):
                            href, label = item["href"], item.get("text", "")
                            break
                except Exception as inspect_error:
                    log("    Anchor inspection warning:", repr(inspect_error))

            save_debug(
                part, "browser_dom",
                html=html,
                details=f"title={title}\nurl={page.url}\nhref={href}\nlabel={label}"
            )
            return href, label, cookies, html, title
        finally:
            await browser.close()

# ------------------------------ ZIP STRUCTURE ----------------------------------
def zip_structure(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return False, "missing_or_empty", 0
    if not zipfile.is_zipfile(path):
        return False, "not_a_zip_or_incomplete", 0
    try:
        with zipfile.ZipFile(path, "r") as archive:
            files = [x for x in archive.infolist() if not x.is_dir()]
            if not files:
                return False, "zip_has_no_files", 0
            if FULL_ZIP_CRC_TEST:
                bad = archive.testzip()
                if bad is not None:
                    return False, f"crc_error:{bad}", len(files)
        return True, "central_directory_passed", len(files)
    except Exception as exc:
        return False, f"zip_error:{exc}", 0

# ------------------------------ SIZE PROBE -------------------------------------
def probe_remote_size(session, url):
    try:
        response = session.head(
            url, allow_redirects=True,
            timeout=(CONNECT_TIMEOUT, min(READ_TIMEOUT, 90))
        )
        raw_size = response.headers.get("Content-Length", "")
        size = int(raw_size) if raw_size.isdigit() else None
        info = {
            "status": response.status_code,
            "content_type": response.headers.get("Content-Type", ""),
            "final_url": response.url,
            "size": size,
            "accept_ranges": response.headers.get("Accept-Ranges", ""),
        }
        response.close()
        return info
    except Exception as exc:
        log("    HEAD probe unavailable (not fatal):", repr(exc))
        return {"status": None, "content_type": "", "final_url": url,
                "size": None, "accept_ranges": "", "error": repr(exc)}

class AccessDeniedError(RuntimeError):
    pass

# ------------------------------ STREAM / RESUME -------------------------------
def hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest

def stream_download(session, url, destination, advertised_size=None):
    destination = Path(destination)
    partial = Path(str(destination) + ".part")
    partial.parent.mkdir(parents=True, exist_ok=True)

    if partial.exists():
        with open(partial, "rb") as handle:
            signature = handle.read(4)
        if signature[:2] != b"PK":
            preserved = partial.with_name(
                partial.name + ".nonzip_" + datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            partial.replace(preserved)
            log("    Preserved non-ZIP partial:", preserved)

    for attempt in range(1, HTTP_RETRIES + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if LIMIT_BYTES is not None and offset > LIMIT_BYTES:
            raise RuntimeError(
                f"Partial file {pretty_size(offset)} exceeds {MAX_GB_PER_PART} GB cap."
            )

        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(
                url, headers=headers, stream=True, allow_redirects=True,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
            ) as response:
                if response.status_code in (401, 403):
                    raise AccessDeniedError(
                        f"HTTP {response.status_code} from download endpoint."
                    )
                if response.status_code not in (200, 206):
                    raise RuntimeError(
                        f"HTTP {response.status_code} from {response.url}"
                    )

                if offset and response.status_code == 206:
                    content_range = response.headers.get("Content-Range", "")
                    match = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", content_range)
                    if not match or int(match.group(1)) != offset:
                        raise RuntimeError(
                            f"Invalid resume response Content-Range={content_range!r}"
                        )
                    total_size = int(match.group(3)) if match.group(3).isdigit() else None
                    mode = "ab"
                else:
                    if offset and response.status_code == 200:
                        log("    Server ignored Range; restarting from byte zero.")
                        partial.unlink(missing_ok=True)
                    mode = "wb"
                    total_size = None

                if total_size is None:
                    content_length = response.headers.get("Content-Length", "")
                    if content_length.isdigit() and response.status_code == 200:
                        total_size = int(content_length)

                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise AccessDeniedError(
                        "Endpoint returned an HTML page instead of ZIP data; "
                        "retrying once with browser-session cookies."
                    )

                if LIMIT_BYTES is not None and total_size is not None and total_size > LIMIT_BYTES:
                    raise RuntimeError(
                        f"Remote archive {pretty_size(total_size)} exceeds "
                        f"{MAX_GB_PER_PART} GB safety cap."
                    )
                if LIMIT_BYTES is not None and advertised_size is not None and advertised_size > LIMIT_BYTES:
                    raise RuntimeError(
                        f"Mendeley advertised size {pretty_size(advertised_size)} exceeds cap."
                    )

                start_bytes = partial.stat().st_size if mode == "ab" and partial.exists() else 0
                received = start_bytes
                last_log = time.time()
                with open(partial, mode) as output:
                    for chunk in response.iter_content(
                        chunk_size=CHUNK_MB * 1024 * 1024
                    ):
                        if not chunk:
                            continue
                        received += len(chunk)
                        if LIMIT_BYTES is not None and received > LIMIT_BYTES:
                            raise RuntimeError(
                                f"Download exceeded {MAX_GB_PER_PART} GB safety cap."
                            )
                        output.write(chunk)
                        if time.time() - last_log >= 20:
                            log(
                                f"    Downloaded {pretty_size(received)}"
                                + (f" / {pretty_size(total_size)}" if total_size else "")
                            )
                            last_log = time.time()

                if total_size is not None and received != total_size:
                    raise IOError(
                        f"Incomplete transfer: received {received} of {total_size} bytes."
                    )

            valid, reason, count = zip_structure(partial)
            if not valid:
                # Some access-denied pages arrive as HTTP 200 with a generic
                # content type. Detect HTML payloads and retry with browser cookies.
                try:
                    with open(partial, "rb") as check_file:
                        first_bytes = check_file.read(1024).lstrip().lower()
                except Exception:
                    first_bytes = b""
                if (first_bytes.startswith(b"<!doctype html")
                        or first_bytes.startswith(b"<html")
                        or b"<html" in first_bytes[:300]):
                    raise AccessDeniedError(
                        "Server returned an HTML access/error page with HTTP success; "
                        "retrying once with browser-session cookies."
                    )
                raise RuntimeError(
                    f"Transfer ended but ZIP structure is not valid: {reason}. "
                    "The .part file is retained for resume/diagnostics."
                )

            digest = hash_file(partial).hexdigest()
            partial.replace(destination)
            return destination.stat().st_size, digest, count

        except AccessDeniedError:
            raise
        except Exception as exc:
            log(f"    HTTP attempt {attempt}/{HTTP_RETRIES} failed: "
                f"{type(exc).__name__}: {exc}")
            if attempt == HTTP_RETRIES:
                raise
            time.sleep(min(3 * attempt, 12))

    raise RuntimeError("Download failed after all retries.")

# ------------------------------ INVENTORY --------------------------------------
def inventory_archive(path):
    rows = []
    counts = {
        "images": 0, "videos": 0, "annotation_or_metadata": 0,
        "nested_archives": 0, "other": 0
    }
    with zipfile.ZipFile(path, "r") as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            ext = Path(item.filename).suffix.lower()
            if ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                kind = "images"
            elif ext in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                kind = "videos"
            elif ext in (".txt", ".xml", ".json", ".csv", ".yaml", ".yml"):
                kind = "annotation_or_metadata"
            elif ext in (".zip", ".7z", ".tar", ".gz"):
                kind = "nested_archives"
            else:
                kind = "other"
            counts[kind] += 1
            rows.append({
                "archive": str(path), "file": item.filename,
                "kind": kind, "extension": ext,
                "size_bytes": item.file_size,
                "compressed_bytes": item.compress_size,
            })
    return rows, counts

# ------------------------------ MAIN WORKFLOW ----------------------------------
async def run_presenceiq_v6():
    if MODE not in ("download_audit", "audit_only"):
        raise ValueError("MODE must be 'download_audit' or 'audit_only'.")
    unknown = [part for part in PARTS if part not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown PARTS: {unknown}")

    report = {
        "version": "V6",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": MODE,
        "parts": {},
        "notes": [
            "Part 1 endpoint fallback is grounded in the user's V4 browser DOM output.",
            "Download All is never clicked; the OneTrust overlay does not intercept direct HTTP.",
            "HTTP resume depends on server Range support.",
            "ZIP central-directory validation is enabled; full CRC validation is optional.",
            "No extraction, splitting, or model training is performed.",
        ],
    }

    log("=" * 88)
    log("PRESENCEIQ | AIRC-SMARTCLASS V6 DIRECT URL DOWNLOAD + AUDIT")
    log("MODE:", MODE)
    log("PARTS:", PARTS)
    log("MAX GB PER PART:", MAX_GB_PER_PART)
    log("DRIVE:", ROOT)
    log("=" * 88)

    for part in PARTS:
        page_url = DATASETS[part]
        part_dir = DOWNLOADS / part
        part_dir.mkdir(parents=True, exist_ok=True)
        destination = part_dir / f"{part}.zip"

        if destination.exists() and not OVERWRITE_VALID_ZIP:
            valid, reason, count = zip_structure(destination)
            if valid:
                log(
                    f"\n[{part}] Existing valid ZIP; skipping: {destination} | "
                    f"{pretty_size(destination.stat().st_size)} | {count} files"
                )
                report["parts"][part] = {
                    "status": "already_valid", "path": str(destination),
                    "size_bytes": destination.stat().st_size,
                    "entry_count": count, "validation": reason,
                }
                continue

        if MODE == "audit_only":
            log(f"[{part}] Audit-only mode.")
            continue

        log(f"\n[{part}] Fetching Mendeley landing page: {page_url}")
        session = None
        href, label, title = None, "", ""
        browser_cookies = []

        try:
            try:
                session, landing_response, href, label, title = fetch_landing_page(page_url)
                log(f"[{part}] Landing page HTTP:", landing_response.status_code)
                log(f"[{part}] Page title:", title or "(not found)")
                if href:
                    log(f"[{part}] Download href found in raw HTML.")
                else:
                    log(f"[{part}] Raw HTML has no download href.")
            except Exception as page_error:
                log(f"[{part}] Landing-page request failed: {repr(page_error)}")
                session = make_session(referer=page_url)

            # Use async browser only if no href and no already-observed endpoint.
            if not href and part not in OBSERVED_DOWNLOAD_HREFS:
                log(f"[{part}] Reading href/cookies from async browser DOM.")
                try:
                    href, label, browser_cookies, html, title = (
                        await get_browser_link_and_cookies(page_url, part)
                    )
                    if browser_cookies:
                        session = make_session(browser_cookies, referer=page_url)
                except Exception as browser_error:
                    log(f"[{part}] Browser DOM inspection failed: {repr(browser_error)}")
                    save_debug(
                        part, "browser_error",
                        details=traceback.format_exc()
                    )

            # Crucial V6 fallback: exact Part 1 endpoint previously observed in V4.
            if not href and part in OBSERVED_DOWNLOAD_HREFS:
                href = OBSERVED_DOWNLOAD_HREFS[part]
                label = label or "Download All 9.31 GB (observed in V4)"
                log(f"[{part}] Using previously observed official href: {href}")

            if not href:
                raise RuntimeError(
                    "No download href available. No endpoint was guessed. "
                    "Inspect reports/debug."
                )

            download_url = urljoin(page_url, href)
            advertised_size = parse_human_size(label)
            log(f"[{part}] Download label:", label or "(not available)")
            log(f"[{part}] Direct endpoint:", download_url)
            log(f"[{part}] Advertised size:", pretty_size(advertised_size))

            probe = probe_remote_size(session, download_url)
            log(
                f"[{part}] HEAD probe: status={probe.get('status')}, "
                f"size={pretty_size(probe.get('size'))}, "
                f"type={probe.get('content_type') or 'unknown'}, "
                f"range={probe.get('accept_ranges') or 'unspecified'}"
            )

            if LIMIT_BYTES is not None:
                if probe.get("size") is not None and probe["size"] > LIMIT_BYTES:
                    raise RuntimeError(
                        f"Remote size {pretty_size(probe['size'])} exceeds "
                        f"{MAX_GB_PER_PART} GB cap."
                    )
                if advertised_size is not None and advertised_size > LIMIT_BYTES:
                    raise RuntimeError(
                        f"Advertised size {pretty_size(advertised_size)} exceeds cap."
                    )

            try:
                size_bytes, sha256, entry_count = stream_download(
                    session, download_url, destination, advertised_size
                )
                method = "direct_http"
            except AccessDeniedError as denied:
                log(f"[{part}] Direct HTTP denied: {denied}")
                log(f"[{part}] Obtaining browser cookies; href will not be clicked.")
                href2, label2, browser_cookies, html, title = (
                    await get_browser_link_and_cookies(page_url, part)
                )
                if href2:
                    download_url = urljoin(page_url, href2)
                    log(f"[{part}] Browser DOM supplied href:", download_url)
                else:
                    log(f"[{part}] Browser DOM still has no href; retaining observed endpoint.")
                session = make_session(browser_cookies, referer=page_url)
                size_bytes, sha256, entry_count = stream_download(
                    session, download_url, destination, advertised_size
                )
                method = "direct_http_with_browser_cookies"

            valid, validation, final_count = zip_structure(destination)
            if not valid:
                raise RuntimeError(f"Final ZIP validation failed: {validation}")

            log(
                f"[{part}] SUCCESS: {destination} | {pretty_size(size_bytes)} | "
                f"{final_count} files | SHA256={sha256}"
            )
            report["parts"][part] = {
                "status": "downloaded", "method": method,
                "page": page_url, "download_url": download_url,
                "path": str(destination), "size_bytes": size_bytes,
                "sha256": sha256, "entry_count": final_count,
                "validation": validation,
            }

        except Exception as exc:
            log(f"[{part}] FAILED: {type(exc).__name__}: {exc}")
            report["parts"][part] = {
                "status": "failed", "page": page_url,
                "error_type": type(exc).__name__, "error": str(exc),
                "traceback": traceback.format_exc()[-12000:],
            }
            save_debug(part, "failure", details=traceback.format_exc())

    # Inventory all ZIPs in the project downloads folder.
    archives = sorted(DOWNLOADS.rglob("*.zip"))
    all_rows, summaries = [], []
    log("\n" + "=" * 88)
    log("ARCHIVE CONTENT AUDIT")
    log("ZIP archives found:", len(archives))

    for archive_path in archives:
        valid, reason, count = zip_structure(archive_path)
        if not valid:
            log(f"  INVALID: {archive_path} ({reason})")
            continue
        try:
            rows, counts = inventory_archive(archive_path)
            all_rows.extend(rows)
            summaries.append({
                "archive": str(archive_path),
                "size_bytes": archive_path.stat().st_size,
                "entry_count": count,
                "type_counts": counts,
                "validation": reason,
            })
            log(
                f"\n{archive_path}: {pretty_size(archive_path.stat().st_size)}; "
                f"{count} files; {counts}"
            )
            for row in rows[:PRINT_FILE_LIMIT]:
                log(f"  [{row['kind']}] {row['file']} ({pretty_size(row['size_bytes'])})")
            if len(rows) > PRINT_FILE_LIMIT:
                log(f"  ... {len(rows) - PRINT_FILE_LIMIT} more entries saved in CSV.")
        except Exception as exc:
            log(f"  AUDIT ERROR: {archive_path}: {repr(exc)}")

    csv_path = REPORTS / "airc_v6_archive_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        columns = [
            "archive", "file", "kind", "extension",
            "size_bytes", "compressed_bytes"
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)

    report["archive_summaries"] = summaries
    report["archives_found"] = len(archives)
    report["inventory_entries"] = len(all_rows)
    report["inventory_csv"] = str(csv_path)
    report["debug_folder"] = str(DEBUG)

    json_path = REPORTS / "airc_v6_download_audit.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    log("\n" + "=" * 88)
    log("FINAL SUMMARY")
    log("Archives found:", len(archives))
    log("Inventory entries:", len(all_rows))
    log("JSON report:", json_path)
    log("CSV inventory:", csv_path)
    log("Debug folder:", DEBUG)
    if not archives:
        log("No archive downloaded. Send the [part1] FAILED section above.")
    else:
        log("Audit complete. No extraction, dataset split, or training performed.")
    log("=" * 88)

await run_presenceiq_v6()
