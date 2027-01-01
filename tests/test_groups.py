from datetime import date

import pytest

from damage.groups import assign_folds, folder_of, group_of, needs_date

BASE = "https://fema-cap-imagery.s3.amazonaws.com/Images/"


def test_folder_is_the_first_part_after_images():
    assert folder_of(BASE + "9213/618232/a.jpg") == "9213"
    assert folder_of(BASE + "CAP_-_Hur_Ian_Sept_2022/Source/23-1/a.jpg") == "CAP_-_Hur_Ian_Sept_2022"


@pytest.mark.parametrize("folder, group", [
    ("3042", "matthew_2016"), ("3047", "matthew_2016"),
    ("9074", "irma_maria_2017"), ("9075", "irma_maria_2017"),
    ("9213", "ida_2021"), ("9073", "9073"),
    ("CAP_-_VT_Flooding_Jul_2023", "CAP_-_VT_Flooding_Jul_2023"),
    ("3", None), ("5", None), ("9189", None),
])
def test_folder_to_disaster(folder, group):
    assert group_of(f"{BASE}{folder}/1/a.jpg", None) == group


@pytest.mark.parametrize("folder, taken, group", [
    ("STG_Test_10062022", date(2022, 10, 2), "ian_2022"),
    ("STG_Test_10062022", date(2020, 7, 30), "hanna_2020"),
    ("CAP_-_Testing", date(2021, 9, 7), "ida_2021"),
    ("CAP_-_Testing", date(2022, 7, 31), "kentucky_floods_2022"),
    ("CAP_-_Testing", date(2022, 9, 25), "fiona_2022"),
    ("2024", date(2016, 3, 14), "south_floods_2016"),
    ("2024", date(2016, 8, 14), "louisiana_floods_2016"),
])
def test_mixed_folders_use_the_photo_date(folder, taken, group):
    url = f"{BASE}{folder}/1/a.jpg"
    assert needs_date(url)
    assert group_of(url, taken) == group


def test_mixed_folder_without_a_date_is_an_error():
    with pytest.raises(ValueError, match="date"):
        group_of(BASE + "2024/1/a.jpg", None)


def test_folds_take_the_largest_group_first():
    photos = {"a": 100, "b": 90, "c": 80, "d": 10}
    serious = {"a": 10, "b": 10, "c": 10, "d": 0}
    assert assign_folds(photos, serious) == {"a": 1, "b": 2, "c": 3, "d": 3}
