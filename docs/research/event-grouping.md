# How LADI v2 photos group into disasters

Research for [issue 4](https://github.com/PSergio984/disaster-damage-triage/issues/4). Checked 1 January 2027.

**Measured** means counted for this note from the data, with the method given in [How this was measured](#how-this-was-measured). Everything else is cited to its source.

## Short answer

Yes, almost every photo can be assigned to one disaster, but not by folder name alone.

- The first folder after `/Images/` is FEMA's **event**. Numbers such as `9213` are FEMA image-archive event IDs, and each has a name (`9213` is "CAP - Hur Ida").
- One disaster can have several folders, and a few folders hold photos from several disasters.
- The official train and validation sets share disasters **on purpose**. We must make our own split.
- A short folder-to-disaster table, plus the photo date for three mixed folders, gives 45 groups covering 8,882 of the 8,923 train and validation photos. The other 41 (0.5%) should be dropped.

## What the folder numbers mean

FEMA publishes the old image archive as a public map layer, [Image_Events_2017_2022](https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/Image_Events_2017_2022/FeatureServer). It describes itself as a copy of "the old Image Events service". Each row has the photo URL, event ID, event name, date and GPS position.

For `/Images/9213/618232/photo.jpg`:

| Part | FEMA field | Meaning |
|---|---|---|
| `9213` | `ImageEventId`, `ImageEventName` | The event, here "CAP - Hur Ida" |
| `618232` | `ImageMissionId` | One upload group for one flight (sortie), not a disaster |

- Measured: both parts matched FEMA's fields for all 5,574 numbered-folder photos found in the layer. All 151 event IDs in the layer have exactly one name.
- Field names are confusing. Civil Air Patrol (CAP) told crews to put the mission number in "Team" and the sortie number in "Mission" ([2021 uploader guide](https://ilwg.cap.gov/media/cms/CAP_FEMA_Uploader_Instructions__23__76498064BE653.pdf)).
- Crews pick the event from a list supplied by CAP's operations center; training flights use "CAP Training" ([same guide](https://ilwg.cap.gov/media/cms/CAP_FEMA_Uploader_Instructions__23__76498064BE653.pdf)). So the folder is a human choice, and it can be wrong.
- Newer folders spell the event name out, then `/Source/`, mission and sortie. Measured: the mission part matched FEMA's 2022 and 2023 layers ([2022](https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/ImageEvents_2022_view/FeatureServer), [2023](https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/ImageEvents_2023_view/FeatureServer)) on every row found.
- These numbers are **not** FEMA disaster declaration numbers. In [OpenFEMA](https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2), 3042 is a 1977 drought in the US Virgin Islands. In the image archive, 3042 is "FL - Hurricane Matthew". OpenFEMA has no disaster 9213.

## Where folder and disaster disagree

### One disaster, several folders

Event names are from FEMA's image layers. Declarations are from [OpenFEMA](https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries).

| Disaster | Folders | Why they belong together |
|---|---|---|
| Hurricane Matthew, Oct 2016 | `3042` `3043` `3045` `3047` | One folder per state (FL, NC, GA, SC). Declared as DR-4283 to DR-4286, all titled Hurricane Matthew |
| Hurricane Dorian, Sep 2019 | `9157` `9160` `9161` | One folder per state (FL, SC, NC). DR-4468, 4464, 4465 |
| Kentucky floods, Jul 2022 | `9227` `CAP_-_KY_Flooding_July_2022` | Same event name, old and new uploader. DR-4663 |
| Montana floods, Jun 2022 | `9222` `CAP_-_MT_Floods_2022` | Same dates, photos 0.5 km apart. DR-4655 |
| Arkansas and Kansas floods, May 2019 | `9124` `9132` `9142` | `9142` is "Shaken Fury - Arkansas"; its photos overlap `9132` in time and place. Adding Kansas (`9124`) is our judgment |
| Midwest floods, Mar 2019 | `9117` `9120` `9121` | Iowa, Missouri and North Dakota floods that began within 10 days. Merging them is our judgment |
| South floods, Mar 2016 | `2024` (March photos) `2025` | Louisiana and Arkansas, both declared from 8 March. DR-4263, DR-4270. Our judgment |
| Storms, Dec 2015 | `2016` `2019` | "MO" and "AR - December Weather". DR-4250, DR-4254. Our judgment |

### One folder, several disasters

Measured from photo dates and GPS, train and validation together:

| Folder | Photos | What is inside |
|---|---|---|
| `STG_Test_10062022` | 152 | 136 taken in Florida on 2-3 Oct 2022 (Hurricane Ian); 16 in south Texas on 30 Jul 2020, days after Hurricane Hanna (EM-3530) |
| `CAP_-_Testing` | 39 | 36 in Louisiana on 7 Sep 2021 (Hurricane Ida); 2 from the Kentucky floods; 1 from Puerto Rico on 25 Sep 2022 (Fiona) |
| `2024` "LA - March Flooding 16" | 30 | 18 from March 2016; 12 from 14 Aug 2016, which belong with `3033` "LA - Flooding Aug 2016" |
| `5` "CAP Training" | 39 | 18 different days from 2016 to 2021, across the country |
| `3` "Josh UAT 2" | 1 | A test upload |
| `9189` "CAP - Hur Laura" | 1 | Taken 20 Feb 2021, six months after Laura, at the time of a winter storm (DR-4590) |

Despite their names, the two "test" folders hold real disaster photos.

## Can date and GPS confirm the grouping?

Mostly yes. They are good for checking the table, but not for replacing it.

- The LADI authors used the same two fields. They kept photos taken within 14 days of the start of a declared disaster and inside an affected county ([paper, section 3.1](https://arxiv.org/abs/2406.02780)).
- Measured: every one of the 9,972 distinct photos has a date and GPS position, from FEMA's layer (9,438) or from the original photo's EXIF data (the 534 the layer lacks).
- Measured: in a random sample of 400 photos found in the layer, EXIF and FEMA positions agreed. For one of them FEMA has two rows, and one row holds a dummy position (1.017, 1.017).
- Measured: the first 200 photos in the resized LADI archive all still carry date and GPS, so the build can read both from the archive.
- FEMA's stored times differ from the camera's by 4 to 10 hours for about a third of the sample. This looks like time zone handling. Use dates, not hours.
- GPS gives the aircraft's position, not the ground in view ([LADI v1 docs](https://github.com/LADI-Dataset/ladi-overview/blob/29f1e8af995259fd23cb75babd8a3aa889243ba2/v1_docs/README.md)).

**Why date and GPS cannot do it alone.** Hurricanes Irma and Maria hit Puerto Rico two weeks apart. Measured: photos from the two folders are as close as 0.17 km and within 14 days. In the other direction, Matthew's photos run from Florida to North Carolina, and Ida's from Louisiana to the New York area.

## Why the audit says "zero overlap"

The [audit](https://github.com/ShuvroSankar/ladi-v2-reproducibility-audit/tree/53b35cf611470f99be03cddbdbf0d43d4e81f998) used the same folder method we did. Its summary claims more than its work shows.

- The README says train, validation and test "share no disaster events in common, in either direction". The paper's abstract says the same.
- Section 5.1 of its paper reports only two comparisons: validation against test, and train against test. Both are empty. It **never reports train against validation**.
- The notebook cell that prints the overlap loads only the validation and test files.
- A later notebook comment calls the official split a "random image-level split", which fits our count and contradicts the README.

Measured: the folder overlap is 46 for train and validation, 0 for train and test, and 0 for validation and test. All 46 validation folders are also in train.

The dataset's authors settle it. Training and validation examples are "randomly drawn from the same disaster incidents" ([paper, section 3.2](https://arxiv.org/abs/2406.02780)).

This matters in practice. Measured: 781 of 893 validation photos have a training photo from the same folder taken within 60 minutes and 5 km; 268 have one within 1 minute and 1 km.

The audit also tests `STG_Test_10062022` as a separate event, but most of that folder is Hurricane Ian. Its leave-one-event-out scores for those two are therefore not fully independent.

## Duplicate rows and other traps in the label files

All measured.

- **No conflicts.** The test file has 1,163 rows and 1,049 distinct URLs: 74 URLs appear twice and 20 appear three times. Every copy has identical labels, in both the `v2` and `v2a` files. Dropping repeats is safe.
- Train (8,030) and validation (893) have no repeated URLs, and no URL is in two splits.
- **Do not train on `train_full`.** Its 9,972 URLs are exactly train, validation **and test** combined.
- The paper reports 892 validation and 1,041 test images. The files hold 893 and 1,049. We found no explanation.

## Recommended rule

**Group by disaster, using a fixed folder table, and keep each group whole on one side of the split.**

1. Take the first folder after `/Images/`.
2. Drop the 41 photos in `3`, `5` and `9189`. (36 are in train, 5 in validation.)
3. Split the mixed folders by photo date:
   - `STG_Test_10062022`: 2022 goes to Ian; 2020 becomes its own group (Hanna).
   - `CAP_-_Testing`: 2021 goes to Ida; July and August 2022 to the Kentucky floods; September 2022 to Fiona.
   - `2024`: August 2016 goes with `3033`; the rest stays in South floods.
4. Merge the folders listed in "One disaster, several folders".
5. Also keep Irma (`9074`) and Maria (`9075`) together. They are two disasters, but they show the same places two weeks apart.
6. Every other folder is its own group.
7. Leave the official test set as it is, minus repeated rows. Its seven folders are all 2023 events.
8. Make the build fail if a group is in both training and validation.

If a new case is unclear, merge. A wrong merge costs a little variety; a wrong split leaks.

**Result (measured).** 45 groups, 8,882 photos, and no group shared with test. Checking every pair of photos in different groups, the only ones within 14 days and 50 km are from Hurricanes Henri and Ida in the Northeast. Their closest photos are 32 km apart, and they are separate storms with separate declarations, so they stay apart.

## Weak spots

- **Few large groups.** Ian is 25% of the photos, Ida 20% and Matthew 13%. Fifteen groups have fewer than 10 photos. Scores will depend heavily on which large storms land in validation, so several group folds are safer than one split.
- **Some merges are judgment.** Floods have no clean edges. The four merges marked above could be drawn differently. They cover 256 photos (3%).
- **The distance check has limits.** It would miss two pieces of one disaster more than 50 km or 14 days apart.
- **The same places come back.** Southern Louisiana was photographed for several different disasters. The rule separates disasters, not places.
- **Test folders are not perfectly clean.** Ten photos in `CAP_-_AR_Storms_APR_2023` have GPS positions in northern California. They are still 2023 photos, so they do not leak, but per-event test scores for Arkansas would be slightly off.

## Not confirmed

- We did not match every photo to a declared county. Declarations were checked per group, not per photo.
- We found no FEMA or CAP document that explains the two "test" folders. Their contents come from dates and GPS only.
- FEMA's layer has no rows for 330 Harvey, 36 Kentucky, 16 `CAP_-_Testing` and all 152 `STG_Test_10062022` photos. We do not know why. Their EXIF data filled the gap.
- EXIF was read for 934 original photos, not all of them. The rest rely on FEMA's layer.

## How this was measured

- **Labels:** the eight CSV files at the start of the [resized LADI v2 archive](https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz) (last modified 1 May 2024). Counts use the `v2a` files; repeats were checked in both versions.
- **FEMA join:** exact match of each photo URL against the three layers linked above. Found: 9,438 of 9,972.
- **EXIF:** read from the start of the original files in FEMA's [public image bucket](https://fema-cap-imagery.s3.amazonaws.com/?list-type=2&delimiter=/&prefix=Images/): all 534 photos missing from the layer, plus 400 others chosen at random with a fixed seed.
- **Distance check:** all pairs of photos in different groups, comparing time and straight-line distance.
- **Audit:** README, paper and notebook read at commit `53b35cf`.
