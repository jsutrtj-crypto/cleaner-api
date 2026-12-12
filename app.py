import io
import os
import numpy as np
from PIL import Image, ImageFilter
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import uvicorn

app = FastAPI(title="SynthID Watermark Cleaner API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok", "engine": "watermarks-remover-fastapi"}

@app.post("/clean")
async def clean(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size

    # 1. Spatial micro-resample
    small = img.resize((max(32, int(w * 0.988)), max(32, int(h * 0.988))), Image.Resampling.BICUBIC)
    restored = small.resize((w, h), Image.Resampling.BICUBIC)

    # 2. Sub-perceptual pixel decorrelation
    arr = np.asarray(restored, dtype=np.int16)
    noise = np.random.randint(-1, 2, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    clean_img = Image.fromarray(arr).filter(ImageFilter.DETAIL)

    # 3. Clean PNG re-encode (strips EXIF, XMP, IPTC, C2PA)
    buf = io.BytesIO()
    clean_img.save(buf, format="PNG", optimize=True)
    return Response(content=buf.getvalue(), media_type="image/png")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
