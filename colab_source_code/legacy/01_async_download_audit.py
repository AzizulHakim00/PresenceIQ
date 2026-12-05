# ============================================================================
# PRESENCEIQ | AIRC-SMARTCLASS | COLAB ASYNC DOWNLOADER + ARCHIVE AUDIT
# ONE GOOGLE COLAB CODE CELL | DRIVE | RE-RUN SAFE | URL BASED
# Fix: use Playwright ASYNC API inside Colab's running asyncio event loop.
# ============================================================================

# --- EDIT ONLY THESE SETTINGS ------------------------------------------------
MODE = "download_audit"             # "download_audit" or "audit_only"
PARTS = ["part1"]                  # Later: ["part1", "part2", "part3"]
MAX_GB_PER_PART = 8                 # Safety cap (download will stop above this size)
PAGE_TIMEOUT_SECONDS = 90
DOWNLOAD_EVENT_TIMEOUT_SECONDS = 240
HTTP_RETRIES = 3
PRINT_FILE_LIMIT = 60
OVERWRITE_VALID_ZIP = False

PAGES = {
    "part1": "https://data.mendeley.com/datasets/5zp8d2wk7b/1",
    "part2": "https://data.mendeley.com/datasets/fw5hs57z78/1",
    "part3": "https://data.mendeley.com/datasets/kk93h9zzbc/1",
}
# -----------------------------------------------------------------------------

import asyncio, sys, subprocess, re, json, os, csv, zipfile, shutil, time
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse

from google.colab import drive
drive.mount('/content/drive', force_remount=False)
ROOT = Path('/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS')
DL_DIR = ROOT / 'downloads'
REPORTS = ROOT / 'reports'
DEBUG = REPORTS / 'debug'
LOCAL_TMP = Path('/content/presenceiq_download_temp')
for folder in [DL_DIR, REPORTS, DEBUG, LOCAL_TMP]:
    folder.mkdir(parents=True, exist_ok=True)

try:
    import requests
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'requests'])
    import requests
try:
    from playwright.async_api import async_playwright, TimeoutError as PWTimeout
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'playwright'])
    from playwright.async_api import async_playwright, TimeoutError as PWTimeout

LIMIT = int(MAX_GB_PER_PART * (1024 ** 3))

def pretty_size(n):
    x = float(n)
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if x < 1024 or unit == 'TB':
            return f'{x:.2f} {unit}'
        x /= 1024

def valid_zip(path):
    if not path.exists() or not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False

def resumable_http(url, destination, cookies, referer):
    """Resume a partial download in Drive using HTTP Range if supported."""
    partial = Path(str(destination) + '.part')
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36',
        'Referer': referer,
    }
    cookie_dict = {c['name']: c['value'] for c in cookies}
    last_error = None
    for attempt in range(1, HTTP_RETRIES + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > LIMIT:
            raise RuntimeError('Partial file already exceeds configured MAX_GB_PER_PART')
        request_headers = dict(headers)
        if offset:
            request_headers['Range'] = f'bytes={offset}-'
        try:
            with requests.get(url, headers=request_headers, cookies=cookie_dict,
                              timeout=(25, 150), stream=True, allow_redirects=True) as response:
                response.raise_for_status()
                if response.status_code not in (200, 206):
                    raise RuntimeError(f'Unexpected status {response.status_code}')
                if offset and response.status_code == 206:
                    cr = response.headers.get('Content-Range', '')
                    if not cr.startswith(f'bytes {offset}-'):
                        raise RuntimeError(f'Unexpected Content-Range: {cr}')
                if offset and response.status_code == 200:
                    # Server does not support resume: restart (no corrupt append).
                    offset = 0
                    partial.unlink(missing_ok=True)
                if not offset and response.status_code == 206:
                    raise RuntimeError('Server returned partial content without Range')
                expected_total = None
                cr = response.headers.get('Content-Range', '')
                if '/' in cr and cr.rsplit('/', 1)[-1].isdigit():
                    expected_total = int(cr.rsplit('/', 1)[-1])
                elif response.status_code == 200:
                    cl = response.headers.get('Content-Length', '')
                    if cl.isdigit(): expected_total = int(cl)
                if expected_total is not None and expected_total > LIMIT:
                    raise RuntimeError(f'Remote file {pretty_size(expected_total)} exceeds safety cap')
                count = offset
                with partial.open('ab' if offset else 'wb') as fout:
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk: continue
                        count += len(chunk)
                        if count > LIMIT:
                            raise RuntimeError(f'Safety cap reached at {pretty_size(count)}')
                        fout.write(chunk)
                if expected_total is not None and count != expected_total:
                    raise IOError(f'Incomplete transfer: {count}/{expected_total} bytes')
            # Do not replace the destination until ZIP structure is verified.
            if not valid_zip(partial):
                raise RuntimeError('HTTP response did not produce a valid ZIP')
            partial.replace(destination)
            return 'HTTP-range', count
        except Exception as exc:
            last_error = exc
            print(f'    HTTP attempt {attempt}/{HTTP_RETRIES}: {type(exc).__name__}: {exc}', flush=True)
            if attempt < HTTP_RETRIES:
                time.sleep(min(attempt * 2, 6))
    raise RuntimeError(f'Direct HTTP transfer failed: {last_error}')

async def find_download_button(page):
    pattern = re.compile(r'download\s*all', re.I)
    for loc in [
        page.get_by_role('button', name=pattern),
        page.get_by_role('link', name=pattern),
        page.get_by_text(pattern),
    ]:
        try:
            for idx in range(min(await loc.count(), 8)):
                item = loc.nth(idx)
                if await item.is_visible() and await item.is_enabled():
                    return item
        except Exception:
            pass
    return None

async def save_diagnostics(page, part, error):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    (DEBUG / f'{part}_{stamp}.txt').write_text(repr(error), encoding='utf-8')
    try: (DEBUG / f'{part}_{stamp}.html').write_text(await page.content(), encoding='utf-8')
    except Exception: pass
    try: await page.screenshot(path=str(DEBUG / f'{part}_{stamp}.png'), full_page=True, timeout=20000)
    except Exception: pass
    print(f'    Debug details saved in: {DEBUG}', flush=True)

async def open_browser(pw):
    options = {'headless': True, 'args': ['--no-sandbox', '--disable-dev-shm-usage']}
    try:
        return await pw.chromium.launch(**options)
    except Exception as exc:
        print(f'Chromium not ready: {str(exc)[:240]}', flush=True)
        print('Installing Chromium once in Colab...', flush=True)
        subprocess.check_call([sys.executable, '-m', 'playwright', 'install', 'chromium'])
        return await pw.chromium.launch(**options)

async def run():
    if MODE not in ('download_audit', 'audit_only'):
        raise ValueError('MODE must be download_audit or audit_only')
    report = {'utc': datetime.now(timezone.utc).isoformat(), 'parts': {}, 'mode': MODE}
    print('=' * 74)
    print('PRESENCEIQ | ASYNC COLAB DOWNLOAD + AUDIT (V3)')
    print('Mode:', MODE, '| Parts:', PARTS)
    print('Drive:', ROOT)
    print('=' * 74)

    if MODE == 'download_audit':
        # Async Playwright is compatible with the running Jupyter/Colab event loop.
        async with async_playwright() as pw:
            browser = await open_browser(pw)
            try:
                context = await browser.new_context(accept_downloads=True)
                page = await context.new_page()
                for part in PARTS:
                    if part not in PAGES:
                        print(f'[{part}] Unknown part: skipped')
                        continue
                    folder = DL_DIR / part
                    folder.mkdir(parents=True, exist_ok=True)
                    dest = folder / f'{part}.zip'
                    if dest.exists() and not OVERWRITE_VALID_ZIP and valid_zip(dest):
                        report['parts'][part] = {'status': 'already_valid', 'path': str(dest)}
                        print(f'[{part}] Existing valid ZIP — skipped ({pretty_size(dest.stat().st_size)})')
                        continue
                    url = PAGES[part]
                    print(f'[{part}] Opening {url}', flush=True)
                    try:
                        response = await page.goto(url, wait_until='domcontentloaded',
                                                   timeout=PAGE_TIMEOUT_SECONDS * 1000)
                        print(f'[{part}] HTTP status: {response.status if response else "unknown"}', flush=True)
                        await page.wait_for_timeout(4500)
                        control = await find_download_button(page)
                        if control is None:
                            raise RuntimeError('Download All was not visible. Mendeley may require sign-in, block automation, or change its page.')
                        print(f'[{part}] Clicking Download All...', flush=True)
                        async with page.expect_download(timeout=DOWNLOAD_EVENT_TIMEOUT_SECONDS * 1000) as info:
                            await control.click(timeout=40000)
                        dl = await info.value
                        print(f'[{part}] Download event: {dl.suggested_filename}; host={urlparse(dl.url).netloc}', flush=True)
                        try:
                            cookies = await context.cookies()
                            # Blocking requests run in a thread so the async browser remains responsive.
                            method, bytes_written = await asyncio.to_thread(
                                resumable_http, dl.url, dest, cookies, url)
                            print(f'[{part}] Saved via {method}: {pretty_size(bytes_written)}', flush=True)
                        except Exception as http_error:
                            print(f'[{part}] HTTP resume unavailable: {http_error}', flush=True)
                            print(f'[{part}] Trying browser-managed download fallback...', flush=True)
                            local = LOCAL_TMP / f'{part}_browser.zip'
                            local.unlink(missing_ok=True)
                            await dl.save_as(str(local))  # waits for completion
                            if local.stat().st_size > LIMIT:
                                raise RuntimeError(f'Browser file exceeds {MAX_GB_PER_PART} GB cap')
                            if not valid_zip(local):
                                raise RuntimeError('Browser download was not a valid ZIP')
                            stage = Path(str(dest) + '.browser.part')
                            shutil.copyfile(local, stage)
                            stage.replace(dest)
                            local.unlink(missing_ok=True)
                        if not valid_zip(dest):
                            raise RuntimeError('Final ZIP failed integrity verification')
                        print(f'[{part}] SUCCESS: {dest} ({pretty_size(dest.stat().st_size)})', flush=True)
                        report['parts'][part] = {'status': 'downloaded', 'path': str(dest),
                                                 'size_bytes': dest.stat().st_size}
                    except Exception as exc:
                        print(f'[{part}] FAILED: {type(exc).__name__}: {exc}', flush=True)
                        report['parts'][part] = {'status': 'failed', 'error': str(exc)}
                        await save_diagnostics(page, part, exc)
            finally:
                await browser.close()

    inventory = []
    archives = sorted(DL_DIR.rglob('*.zip'))
    print('\nARCHIVE AUDIT:')
    print('ZIP files detected:', len(archives))
    for archive in archives:
        if not valid_zip(archive):
            print(f'  INVALID: {archive}')
            continue
        kinds = {'images': 0, 'videos': 0, 'annotations_or_metadata': 0, 'other': 0}
        with zipfile.ZipFile(archive) as z:
            entries = [i for i in z.infolist() if not i.is_dir()]
            for i in entries:
                suffix = Path(i.filename).suffix.lower()
                kind = ('images' if suffix in ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
                        else 'videos' if suffix in ('.mp4', '.avi', '.mov', '.mkv')
                        else 'annotations_or_metadata' if suffix in ('.txt', '.xml', '.json', '.csv', '.yaml', '.yml')
                        else 'other')
                kinds[kind] += 1
                inventory.append({'archive': str(archive), 'name': i.filename,
                                  'kind': kind, 'size_bytes': i.file_size})
        print(f'  {archive.name}: {pretty_size(archive.stat().st_size)}; {len(entries)} entries; {kinds}')
        for row in [r for r in inventory if r['archive'] == str(archive)][:PRINT_FILE_LIMIT]:
            print(f"    {row['kind']}: {row['name']} ({pretty_size(row['size_bytes'])})")

    csv_path = REPORTS / 'airc_archive_inventory.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['archive', 'name', 'kind', 'size_bytes'])
        writer.writeheader()
        writer.writerows(inventory)
    json_path = REPORTS / 'airc_async_download_audit.json'
    report['archives_found'] = len(archives)
    report['archive_entries'] = len(inventory)
    json_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\nREPORTS:', json_path, '|', csv_path)
    if not archives:
        print('No ZIP yet. Check [part1] FAILED and reports/debug for a Mendeley-side blocker.')
    else:
        print('Archive audit complete. No model training performed.')

# REQUIRED IN GOOGLE COLAB: top-level await (NOT asyncio.run()).
await run()
