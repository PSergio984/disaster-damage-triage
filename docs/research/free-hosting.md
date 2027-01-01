# Can the model run on a free host?

Research for [issue 7](https://github.com/PSergio984/disaster-damage-triage/issues/7). Checked 1 January 2027. Nothing was deployed and no account was opened.

"Measured" means we ran it ourselves; the method is at the end. **Inference** marks our own reasoning. Everything else links to its source.

## Answer

| Host | Verdict |
|---|---|
| Render free | **Fits with conditions.** Memory is fine for EfficientNet-B0. The slow part is the CPU: expect about 1 second per photo, and about a minute of waiting after the service has slept. |
| Cloud Run | **Fits with conditions.** The free allowance is far more than a demo needs, but it requires a billing account with a card or other payment method. |

Conditions for Render free:

1. Host a small model such as EfficientNet-B0. ConvNeXt-Tiny fits in memory with the settings below but takes about 6 seconds per photo. The BiT-50 file we tried went over 512 MB.
2. Turn off ONNX Runtime's memory arena (`enable_cpu_mem_arena = False`) and set `intra_op_num_threads = 1`.
3. Shrink big JPEGs while decoding, with Pillow's `Image.draft()`, and set a limit on photo size in pixels.
4. Run one server process and handle one photo at a time.
5. Tell users and reviewers that the first visit can take a minute or more.

Conditions for Cloud Run:

1. Someone adds a card or other payment method.
2. Use request-based billing, no minimum instances, a low maximum instance count, and 1 vCPU with 1 GiB of memory.
3. Send photos in requests under 32 MiB.

## Limits from the official docs

| | Render free web service | Cloud Run service |
|---|---|---|
| Memory | [512 MB][r-plans] | [512 MiB by default][g-mem], [up to 32 GiB][g-quota] |
| CPU | [0.1 CPU][r-plans] | [1 vCPU by default, 0.08 to 8][g-cpu] |
| Docker | [Yes: builds a Dockerfile or pulls an image][r-docker] | [Yes, it runs container images][g-contract] |
| Image size | [10 GB compressed][r-image], stated for pulled images | [No direct limit][g-quota] |
| Free allowance per month | [750 instance hours per workspace][r-free], [5 GB outbound data][r-band], [500 build minutes][r-build] | [180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests][g-price], [1 GB outbound data from North America][g-free] |
| Sleep | [After 15 minutes without traffic][r-free] | Scales to zero; an idle instance [may be kept up to 15 minutes][g-scale] |
| Wake | [About one minute][r-free], with a loading page in browsers | No fixed time given. The app must [listen within 4 minutes][g-contract]. [Extra CPU at startup][g-cpu] is on by default for new services |
| Request time limit | [Responses can take up to 100 minutes][r-time] | [5 minutes by default, 60 at most][g-timeout] |
| Request size limit | **Not found in Render's docs** | [32 MiB over HTTP/1][g-quota] |
| Card needed | [No payment required][r-first] for the free tutorial | [Yes: a billing account][g-free], and sign-up asks for a card or other payment method |
| Going over the allowance | Without a payment method, free services are [suspended, or builds stop, until next month][r-free]. With one, extra data and build minutes are billed | [Usage past the free tier is billed][g-price] |

Other points that matter:

- **Render hours:** 750 covers one service running all month (31 days is 744 hours). All free services in a workspace share it.
- **Render restarts:** it [may restart a free service at any time][r-free], and local files are lost when that happens or when it sleeps. Keep the model inside the image and store nothing on disk.
- **Render health checks:** a check must answer [within 5 seconds][r-health]. After 15 seconds of failures Render stops sending traffic, and after 60 seconds it restarts the service. Keep the health route light.
- **Cloud Run memory:** going over the limit [ends the instance][g-mem]. Files written to disk [also use memory][g-contract], so a large upload counts.
- **Cloud Run billing:** with request-based billing, time counts [while starting, shutting down or handling a request][g-price], rounded up to 100 ms. The allowance is worked out at Tier 1 prices, so pick a Tier 1 region such as `us-central1`.
- **Cloud Run trial:** a Free Trial account is [closed after 90 days or once its $300 credit is spent][g-free], and its services stop, unless it is upgraded to a paid account.
- **Cloud Run image storage:** the first [0.5 GiB in Artifact Registry][g-ar] is free.
- **Cost safety:** an alerts-only budget [does not cap spending][g-budget]. A [maximum instance count][g-max] limits it, but can be exceeded briefly.

**Inference:** image size is not a problem on either host. The [slim Python 3.13 image](https://hub.docker.com/_/python) (43 MB), the Linux packages for ONNX Runtime, NumPy and Pillow (51 MB, sizes from PyPI) and a 21 MB model come to about 115 MB compressed, plus a little for FastAPI.

**Inference:** if every photo used a full second of 1 vCPU and 1 GiB, 180,000 photos a month would fit in Cloud Run's allowance, not counting startup time.

## Measured memory

**These are Windows figures and only approximate a Linux container.** Windows counts memory differently, so leave a margin and check again in the real container.

Peak memory in MiB for the whole server: Python, FastAPI, ONNX Runtime, Pillow and the model. Each cell gives the larger of two Windows counters, peak working set and peak committed memory, to be cautious. The limit to beat on Render is 512 MB.

| Model and input | 1800x1200 photo | 6000x4000 photo | 6000x4000, both savings on |
|---|---:|---:|---:|
| MobileNetV3-Large, 224x224 | 141 | 309 | not run |
| MobileNetV3-Large, 512x512 | 182 | 356 | 170 |
| EfficientNet-B0, 224x224 | 157 | 328 | not run |
| EfficientNet-B0, 512x512 | 377 | **550** | 190 |
| EfficientNet-B0, 672x448 | 374 | **540** | 200 |
| ConvNeXt-Tiny, 224x224 | 257 | 432 | not run |
| ConvNeXt-Tiny, 512x512 | 464 | **636** | 295 |
| ConvNeXt-Tiny, 672x448 | 461 | **628** | 309 |
| BiT-50, 672x448 | **646** | **645** | **645** |

"Both savings" means arena off plus `Image.draft()`. Bold is over the limit. 672x448 is the size suggested in the model research for [issue 6](https://github.com/PSergio984/disaster-damage-triage/issues/6).

- **Before any photo arrives,** the server uses about 110 MiB with EfficientNet-B0 and 200 MiB with ConvNeXt-Tiny.
- **Decoding can be the real peak.** At 224 input, EfficientNet-B0 went from 157 MiB with the small photo to 328 with the 24-megapixel one, and to 518 with a 48-megapixel one (8064x6048).
- **`draft()` fixes most of that.** The same two big photos then peaked at 142 and 146 MiB. A progressive JPEG of 24 megapixels still needed 211.
- **A wasted copy:** calling `convert("RGB")` on a photo that is already RGB makes a second full-size copy. Skipping it cut the 24-megapixel peak from 328 to 235 MiB.
- **The arena costs more than the model.** For the 1800x1200 photo at 512 input, turning it off cut EfficientNet-B0 from 377 to 191 MiB and ConvNeXt-Tiny from 464 to 295, with no clear slowdown.
- **No sign of a leak:** 40 large photos in a row peaked at 192 MiB (EfficientNet-B0, 512 input, both savings on).
- **BiT-50 needs its own test.** The file we used is 196 MB, about twice what its parameter count suggests, so a cleaner export may need less.

`draft()` only helps with some formats, mainly JPEG ([Pillow docs][pillow]). The arena is [on by default][ort-arena].

## Measured speed

One 1800x1200 photo, one thread, whole request. "At 0.1 CPU" was measured with Windows holding the server to a tenth of one core and 512 MiB. "CPU time x 10" is the simple estimate for steady use.

| Model and input | Full core | CPU time x 10 | At 0.1 CPU, median |
|---|---:|---:|---:|
| MobileNetV3-Large, 224x224 | 24 ms | 0.3 s | 0.5 s |
| EfficientNet-B0, 224x224 | 33 ms | 0.3 s | uneven: 0.05 s to 0.6 s |
| EfficientNet-B0, 512x512 | 89 ms | 0.9 s | 0.6 s to 1.2 s (two runs) |
| EfficientNet-B0, 672x448 | 104 ms | 1.0 s | 1.2 s |
| ConvNeXt-Tiny, 224x224 | 106 ms | 1.1 s | 1.2 s |
| ConvNeXt-Tiny, 512x512 | 545 ms | 5.4 s | 4.8 s |
| ConvNeXt-Tiny, 672x448 | 596 ms | 5.8 s | 6.2 s |
| BiT-50, 672x448 | 504 ms | 5.1 s | not run |

- **Small photos:** decoding and resizing one 1800x1200 photo took 15 to 20 ms on a full core.
- **Large photos:** the 24-megapixel photo took about 160 ms to decode, or 55 to 90 ms with `draft()` on a quiet run. At 0.1 CPU, EfficientNet-B0 at 512 input took about 1.8 seconds for it, with both savings on.
- **Startup:** importing the packages and loading the model took under 1 second on a full core and 5 to 8 seconds at 0.1 CPU. We don't know whether Render's "about one minute" already includes the app's own startup.
- **Threads:** ONNX Runtime uses [one thread per physical core by default][ort-threads]. At 0.1 CPU with that default, EfficientNet-B0 at 224 was slower and less steady: median 1.2 seconds, worst 3.0.
- **Batches:** **inference**, 100 photos through EfficientNet-B0 at 672x448 would take about two minutes on Render free. Send one photo per request and show results as they arrive.

Render's processor is probably slower than the one used here, so treat these times as the good case.

## Not confirmed

- Render's request size limit. We searched the 246 pages in its docs index and found none stated. Test a large upload early.
- Whether Render sign-up ever asks for a card. The docs say no payment is needed, but we did not sign up.
- Whether Render lets a free service briefly use more than 0.1 CPU.
- Real memory and speed in a Linux container on either host.
- Cloud Run's actual cold start time for this app.
- Our trained model. These are public models with their original 1,000-class output or similar. Ours will have a smaller final layer, so the figures should be close.

**Confidence:** high on the documented limits, medium on memory, low to medium on exact speed on Render.

## Method

- **Server:** FastAPI 0.170.9, ONNX Runtime 1.32.0 (CPU), Pillow 13.0.0 and NumPy 2.6.0 on Python 3.13, on Windows, without Docker. One route takes an uploaded JPEG, decodes it, resizes it, scales the values and runs the model.
- **Models:** from the [ONNX model zoo on Hugging Face](https://huggingface.co/onnxmodelzoo): [MobileNetV3-Large](https://huggingface.co/onnxmodelzoo/mobilenetv3_large_100_Opset17), [EfficientNet-B0](https://huggingface.co/onnxmodelzoo/efficientnet_b0_Opset17), [ConvNeXt-Tiny](https://huggingface.co/onnxmodelzoo/convnext_tiny_in22ft1k_Opset17) and [BiT-50](https://huggingface.co/onnxmodelzoo/resnetv2_50x1_bit_distilled_Opset16). The files have a fixed 224x224 input, so we edited the input shape for the other sizes. That changes cost, not weights.
- **Photos:** made-up images with camera-like noise, saved as JPEG quality 90: 1800x1200 (0.7 MB), 6000x4000 (6.7 MB) and 8064x6048 (13.2 MB). Real photos with more detail will decode a little slower.
- **Memory:** each row used a new server process and 3 to 5 uploads, one at a time. Peaks come from the counters Windows keeps for the process, so short spikes are included.
- **CPU limit:** a Windows job object with a hard cap. Windows hands out the allowance in bursts, so short requests can look faster or slower than their average. The estimate from CPU time is steadier.
- **Noise:** other programs were running, and repeat runs differed, at worst by more than half. Three to 12 requests per row is enough to choose a host, not to compare models closely.

[r-plans]: https://render.com/docs/compute-plans
[r-free]: https://render.com/docs/free
[r-docker]: https://render.com/docs/docker
[r-image]: https://render.com/docs/deploying-an-image
[r-band]: https://render.com/docs/outbound-bandwidth
[r-build]: https://render.com/docs/build-pipeline
[r-time]: https://render.com/docs/render-vs-heroku-comparison
[r-first]: https://render.com/docs/your-first-deploy
[r-health]: https://render.com/docs/health-checks
[g-mem]: https://docs.cloud.google.com/run/docs/configuring/services/memory-limits
[g-cpu]: https://docs.cloud.google.com/run/docs/configuring/services/cpu
[g-quota]: https://docs.cloud.google.com/run/quotas
[g-price]: https://cloud.google.com/run/pricing
[g-free]: https://docs.cloud.google.com/free/docs/free-cloud-features
[g-scale]: https://docs.cloud.google.com/run/docs/about-instance-autoscaling
[g-contract]: https://docs.cloud.google.com/run/docs/container-contract
[g-timeout]: https://docs.cloud.google.com/run/docs/configuring/request-timeout
[g-ar]: https://cloud.google.com/artifact-registry/pricing
[g-budget]: https://docs.cloud.google.com/billing/docs/how-to/budgets
[g-max]: https://docs.cloud.google.com/run/docs/configuring/max-instances
[ort-arena]: https://onnxruntime.ai/docs/api/python/api_summary.html
[ort-threads]: https://onnxruntime.ai/docs/performance/tune-performance/threading.html
[pillow]: https://pillow.readthedocs.io/en/stable/reference/Image.html
