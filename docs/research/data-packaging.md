# How reviewers get the data

Research for [issue 5](https://github.com/PSergio984/disaster-damage-triage/issues/5). Checked 1 January 2027. Nothing has been uploaded.

"Measured" means we ran it ourselves; the method is at the end. Everything else links to its source.

## Recommendation

- **Copy:** every labelled photo, longest side 512 px, JPEG quality 85, keeping only the GPS block and any photographer credit from the EXIF data. About **450 MB** (estimate), in one zip with the label CSVs and a licence notice.
- **Host:** one file on a **GitHub Release** of this repo. No account is needed, and it fits well under the 2 GiB file limit.
- **If the host is down:** download the official 3.49 GB archive from Amazon S3 and run the same resize script, kept in this repo. That also needs no account.

The README should give one download command, the zip's SHA-256 checksum and the fallback command. The course asks for the dataset to be committed or for clear download instructions ([rubric](https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/projects/README.md)), so this meets the data half of the reproducibility point. The other half is that the notebook and training script run without errors.

512 px assumes the models train at 512 px or less. If that changes, the 768 px copy (about 1 GB) still fits in one release file.

## Size at each resolution

Measured on 444 photos, then scaled to the 9,972 photos in the label files.

| Longest side | Mean per photo, GPS and credit only | Total, GPS and credit only | Likely range | Total, full EXIF kept |
| --- | --- | --- | --- | --- |
| 256 px | 12.7 KB | **126 MB** | 118 to 134 MB | 333 MB |
| 384 px | 26.1 KB | **260 MB** | 243 to 276 MB | 467 MB |
| 512 px | 45.3 KB | **452 MB** | 422 to 482 MB | 659 MB |
| 768 px | 96.4 KB | **961 MB** | 896 to 1,025 MB | 1,168 MB |

1 MB is 1,000,000 bytes.

- The full EXIF block averages 21 KB per photo. At 256 px that is more than the picture itself, so trimming it matters.
- **Main assumption:** the first 150 MiB of the archive looks like the rest of it. The sample is the start of the file, not a random draw. It covers 37 top-level folders, and the range comes from resampling whole folders, but it cannot correct for a start that is unusual.
- **Cross-check:** scaling by file bytes instead of photo count gives totals about 3% lower (440 MB at 512 px).

## Does GPS survive a resize?

Measured with Pillow 13.0.0 at quality 85:

| How the photo is saved | Photos with GPS afterwards |
| --- | --- |
| Original in the archive | 444 of 444 |
| Plain `thumbnail()` then `save()` | 0 of 444 |
| `save(..., exif=<original EXIF>)` | 444 of 444, GPS values identical |
| `save(..., exif=<GPS and credit only>)` | 444 of 444, GPS values identical |

So GPS is lost unless it is passed to `save()`. Pillow documents that [`exif` save option](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#jpeg-saving). The tested way to keep only what we need:

```python
GPS, COPYRIGHT, ARTIST = 0x8825, 0x8298, 0x013B
old, new = im.getexif(), Image.Exif()
new.get_ifd(GPS).update(old.get_ifd(GPS))
for tag in (COPYRIGHT, ARTIST):
    if tag in old:
        new[tag] = old[tag]
im.thumbnail((512, 512), Image.Resampling.LANCZOS)
im.save(out, "JPEG", quality=85, exif=new.tobytes())
```

This drops everything else, including capture time and camera model. It also drops the rotation tag. All 444 photos had the "no rotation" value, but the real script should rotate any photo that does not.

We checked that the coordinates are unchanged, not that they are correct on the ground.

## What the licence asks for

**The licence is CC BY 4.0, as stated by the publishers:**

- The [dataset card](https://huggingface.co/datasets/MITLL/LADI-v2-dataset) says "MIT for code, CC-by-4.0 for data".
- The [AWS registry entry](https://github.com/awslabs/open-data-registry/blob/main/datasets/ladi.yaml) for the S3 bucket says the same: CC BY 4.0.
- The [LADI repo](https://github.com/LADI-Dataset/ladi-overview) carries an MIT licence file. Its README does not state a data licence.
- **The S3 archive itself:** we found no licence statement. There is no licence file at the [top level of the bucket](https://ladi.s3.amazonaws.com/?list-type=2&delimiter=/) or in the part of the archive we read. We did not read the rest.

**Publishing a smaller copy is allowed.** [Section 3(a) of the licence](https://creativecommons.org/licenses/by/4.0/legalcode.en#s3a) then requires us to:

1. Keep the creator names, copyright notice, licence notice, warranty disclaimer notice and source link that came with the data.
2. Say that we changed it.
3. Say it is under CC BY 4.0 and link to the licence.

[Section 2(a)](https://creativecommons.org/licenses/by/4.0/legalcode.en#s2a) adds that we may not put extra restrictions on it or suggest that the creators endorse us.

A notice inside the zip and on the release page can cover this. Draft:

> LADI v2 dataset by Samuel Scheele, Katherine Picchione and Jeffrey Liu (MIT Lincoln Laboratory), with photos and labels by the Civil Air Patrol. © 2024 Massachusetts Institute of Technology. Source: https://huggingface.co/datasets/MITLL/LADI-v2-dataset and https://ladi.s3.amazonaws.com/ladi_v2_resized.tar.gz. Licensed under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. Provided as is, without warranties. Changes: photos shrunk to 512 px on the longest side and saved again as JPEG; photo metadata removed except GPS and photographer credit. Not endorsed by the creators.

- The authors also ask users to [cite their paper](https://arxiv.org/abs/2406.02780).
- Measured: 8 of the 444 photos carry their own copyright tag and 10 carry an artist tag. That is why the copy keeps those two tags.
- This is a plain reading of the licence, not legal advice.

## Where it can be hosted

| | GitHub Release | Hugging Face dataset, free account |
| --- | --- | --- |
| Per file | [Under 2 GiB](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) | [500 GB hard limit; under 200 GB advised](https://huggingface.co/docs/hub/storage-limits) |
| Total | [No limit; up to 1,000 files per release](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) | [No limit per repo. Public storage is "best-effort", with no fixed number](https://huggingface.co/docs/hub/storage-limits) |
| Download limits | [No bandwidth limit](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) | [3,000 file requests per 5 minutes per IP without an account; may change](https://huggingface.co/docs/hub/rate-limits) |
| Without an account | Yes. [Documented for public repos](https://docs.github.com/en/rest/releases/assets#get-a-release-asset), and measured | Yes, if the dataset is public and [not gated](https://huggingface.co/docs/hub/datasets-gated). Measured |

Both would work. GitHub wins because the copy sits beside the code and needs no second site. Committing the photos to Git is a poor fit: GitHub [blocks files over 100 MiB and advises keeping repos under 1 GB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

## Two traps in the official data

- **The Hugging Face copy is not a good fallback.** Its `main` branch is [29 GB](https://huggingface.co/datasets/MITLL/LADI-v2-dataset/blob/main/data/train/dataset_info.json). Measured: all 106 photos in four of its test files were stored without any EXIF data, so no GPS. We did not check the other files.
- **The test label file repeats photos.** Measured: `ladi_v2a_labels_test_resized.csv` has 1,163 rows but only 1,049 different photos. The repeated rows agree with each other. Remove repeats before scoring. Train (8,030) and validation (893) have none, and no photo is in more than one split.

## Not confirmed

- The true total size. Only a full build will give it.
- That the archive holds exactly the 9,972 labelled photos. The sample suggests a number close to that.
- Whether 512 px is enough for good accuracy. That is a modelling question.
- A full download from either host as a reviewer would do it. We fetched only the first 1,000 bytes of an existing public file on each.

## How we measured

1. Fetched the first 150 MiB of `ladi_v2_resized.tar.gz` (3,486,931,242 bytes) with an HTTP range request. It held the 8 label files and 444 complete photos.
2. Resized every photo with Pillow 13.0.0, `thumbnail()` with the Lanczos filter, never enlarging, and saved as JPEG quality 85 with default settings.
3. Multiplied the mean file size by 9,972, the number of different photos in the train, validation and test label files. Zip overhead is not included.
4. Likely range: 95% interval from 2,000 resamples of the 37 top-level photo folders.
5. GPS check: reopened each saved photo and compared its GPS block with the original. The plain and full-EXIF saves were checked at 512 px, the trimmed save at 256 px.
6. Account check: requested one public file from each host with no login.
