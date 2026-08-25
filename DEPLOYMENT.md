# KoKI RunPod deployment

1. Put this folder in a private GitHub repository or build it into a private
   Docker image.
2. In RunPod, choose **Serverless → New endpoint → Deploy from a GitHub
   repository** (or **Deploy from a Docker image** if you built the image).
3. Use endpoint type **Queue**.
4. Choose the standard **24 GB** GPU group. Enable **RTX A5000** and
   **GeForce RTX 3090**. Do not enable RTX PRO 6000 Blackwell, RTX 5090, RTX
   5080, or other Blackwell GPUs with this PyTorch image.
5. Set **Minimum workers** to `0`.
6. Set **Maximum workers** to `1`.
7. Set **Idle timeout** to `5` seconds.
8. Set **Execution timeout** to `1200` seconds.
9. Set **Container disk** to at least `20 GB`.
10. In the **Model** field enter `Qwen/Qwen3-VL-4B-Instruct` so RunPod caches
   the model.
11. Add `KOKI_ALLOWED_HOST=koki.ntekcache.com` as an environment variable.
12. Create the endpoint. Copy only its Endpoint ID.
13. Create a new **Restricted** RunPod API key and grant Read/Write permission
    only to this endpoint. Save the Endpoint ID and API key privately under
    **KoKI → Settings → RunPod Serverless GPU**.
14. Select **RunPod GPU**, keep automatic dispatch enabled, and save.
15. Open **KoKI → AI worker**, test the API, wake-test the worker, then submit
    one queued job. Keep KoKI's maximum outstanding jobs at `1` until that
    photograph succeeds.

Keep the endpoint at zero minimum workers. A zero worker count while idle is
healthy and prevents continuous GPU charges.
