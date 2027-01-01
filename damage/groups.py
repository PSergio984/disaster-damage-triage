"""Group photos by disaster, so one disaster never sits on both sides of a split.

Folder numbers are FEMA image-archive events, not disasters. The reasons for each
merge are in the ticket "How do LADI v2 photos group into disasters?".
"""

from datetime import date

FOLDERS = {
    "matthew_2016": ("3042", "3043", "3045", "3047"),
    "dorian_2019": ("9157", "9160", "9161"),
    "irma_maria_2017": ("9074", "9075"),  # same places, two weeks apart
    "ida_2021": ("9213",),
    "ian_2022": ("CAP_-_Hur_Ian_Sept_2022",),
    "fiona_2022": ("CAP_-_TS_Fiona_Sept_2022",),
    "kentucky_floods_2022": ("9227", "CAP_-_KY_Flooding_July_2022"),
    "montana_floods_2022": ("9222", "CAP_-_MT_Floods_2022"),
    "plains_floods_2019": ("9124", "9132", "9142"),
    "midwest_floods_2019": ("9117", "9120", "9121"),
    "louisiana_floods_2016": ("3033",),
    "south_floods_2016": ("2025",),
    "december_storms_2015": ("2016", "2019"),
}
GROUP_OF_FOLDER = {folder: group for group, folders in FOLDERS.items() for folder in folders}

# Training flights, a test upload and one misfiled photo.
DROPPED = ("3", "5", "9189")

# Folders holding several disasters: each group starts on the given day.
MIXED = {
    "STG_Test_10062022": ((date.min, "hanna_2020"), (date(2022, 1, 1), "ian_2022")),
    "CAP_-_Testing": (
        (date.min, "ida_2021"),
        (date(2022, 1, 1), "kentucky_floods_2022"),
        (date(2022, 9, 1), "fiona_2022"),
    ),
    "2024": ((date.min, "south_floods_2016"), (date(2016, 8, 1), "louisiana_floods_2016")),
}


def folder_of(url):
    return url.split("/Images/")[1].split("/")[0]


def needs_date(url):
    return folder_of(url) in MIXED


def group_of(url, taken):
    """Return the photo's disaster, or None when the photo should be dropped."""
    folder = folder_of(url)
    if folder in DROPPED:
        return None
    if folder in MIXED:
        if taken is None:
            raise ValueError(f"{url} needs a date: its folder holds several disasters")
        return [group for start, group in MIXED[folder] if start <= taken][-1]
    return GROUP_OF_FOLDER.get(folder, folder)


def assign_folds(photos, serious, folds=3):
    """Give each group to the fold with the smallest share of photos and serious cases.

    photos and serious map each group to its count. The largest group goes first.
    """
    total_photos, total_serious = sum(photos.values()), sum(serious.values())
    load = dict.fromkeys(range(1, folds + 1), 0.0)
    fold_of = {}
    for group in sorted(photos, key=lambda g: (-photos[g], g)):
        fold = min(load, key=load.get)
        load[fold] += photos[group] / total_photos + serious[group] / total_serious
        fold_of[group] = fold
    return fold_of
