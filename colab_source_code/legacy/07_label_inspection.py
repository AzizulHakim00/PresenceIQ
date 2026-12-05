
from google.colab import drive
drive.mount('/content/drive', force_remount=False)

import zipfile, csv, io, os
from pathlib import PurePosixPath

ZIP_PATH = (
    "/content/drive/MyDrive/PresenceIQ/AIRC_SMARTCLASS/"
    "downloads/part1/part1.zip"
)

print("=" * 70)
print("PRESENCEIQ | CLASS MAPPING DIAGNOSTIC")
print("=" * 70)

with zipfile.ZipFile(ZIP_PATH, "r") as z:
    names = z.namelist()

    candidates = [
        n for n in names
        if PurePosixPath(n).name.casefold() == "labels_list.csv"
    ]

    print("\nLABEL LIST FILES FOUND:", len(candidates))

    for path in candidates:
        print("\nFILE:", path)
        raw = z.read(path)

        print("SIZE:", len(raw), "bytes")
        print("RAW CONTENT:")
        print(raw.decode("utf-8-sig", errors="replace"))

        text = raw.decode("utf-8-sig", errors="replace")

        print("\nCSV PARSING:")
        for delimiter in [",", ";", "\t"]:
            reader = csv.reader(io.StringIO(text), delimiter=delimiter)
            rows = list(reader)
            print("\nDELIMITER:", repr(delimiter))
            for row in rows[:10]:
                print(row)

    print("\nOTHER CSV FILES:")
    for n in names:
        if n.lower().endswith(".csv"):
            print(n)

print("\nDIAGNOSTIC COMPLETE")
