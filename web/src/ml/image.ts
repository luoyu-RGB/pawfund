// Browser image preprocessing matching src/embed.py (224x224 RGB, ImageNet norm, NCHW float32).
export const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

export async function fileToTensor(file: Blob | HTMLImageElement): Promise<Float32Array> {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D context unavailable");

  let src: CanvasImageSource;
  let closeLater: (() => void) | undefined;
  if (file instanceof HTMLImageElement) {
    src = file;
  } else {
    const bmp = await createImageBitmap(file);
    src = bmp;
    closeLater = () => bmp.close();
  }

  ctx.drawImage(src, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  closeLater?.();

  const { data } = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const hw = IMAGE_SIZE * IMAGE_SIZE;
  const out = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    out[i] = (r - MEAN[0]) / STD[0];
    out[hw + i] = (g - MEAN[1]) / STD[1];
    out[2 * hw + i] = (b - MEAN[2]) / STD[2];
  }
  return out;
}
