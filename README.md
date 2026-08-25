# KoKI RunPod Worker v0.8.1

This is the private serverless GPU processor for `koki.ntekcache.com`.

It downloads one short-lived leased image, runs local barcode and OCR helpers,
uses the official Apache-2.0 `Qwen/Qwen3-VL-4B-Instruct` model, and sends the
structured result back to KoKI. It contains no database password, RunPod API
key, WooCommerce secret, or permanent KoKI worker token.

Deploy it as a **queue-based Serverless endpoint** with minimum workers `0` and
maximum workers `1`. Select the standard 24 GB GPU group and use an Ampere GPU
such as an RTX A5000 or RTX 3090. Do not enable Blackwell GPUs with this image.
In the endpoint's Model field,
enter `Qwen/Qwen3-VL-4B-Instruct` to enable RunPod model caching.

Version 0.8.1 adds tolerant JSON parsing, one automatic strict-JSON repair pass,
and a larger output allowance for mixed photographs.

Set this environment variable if the KoKI hostname ever changes:

`KOKI_ALLOWED_HOST=koki.ntekcache.com`

See `DEPLOYMENT.md` for the exact console settings.
