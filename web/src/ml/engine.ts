// Central lazy loader for all client-side models & static data.
import type { GbmModel } from "./gbm";
import type { TextModel } from "./text";
import type { PhotoHeads, PhotoAnalysis } from "./photo";
import { scoreEmbedding } from "./photo";
import { fileToTensor, IMAGE_SIZE } from "./image";
import type { CatalogPet } from "./recommend";

export interface LabelData {
  breeds: { id: number; type: number; name: string }[];
  colors: { id: number; name: string }[];
  states: { id: number; name: string }[];
}

export interface CoreAssets {
  adoptionModel: GbmModel;
  textModel: TextModel;
  fraudModel: GbmModel;
  labels: LabelData;
  catalog: CatalogPet[];
  reports: Record<string, unknown> | null;
}

let corePromise: Promise<CoreAssets> | null = null;
export function loadCoreAssets(): Promise<CoreAssets> {
  if (!corePromise) {
    corePromise = (async () => {
      const [adoptionModel, textModel, fraudModel, labels, catalog, reports] =
        await Promise.all([
          fetch("./models/adoption_lgbm.json").then((r) => r.json()),
          fetch("./models/text_model.json").then((r) => r.json()),
          fetch("./models/fraud_lgbm.json").then((r) => r.json()),
          fetch("./models/labels.json").then((r) => r.json()),
          fetch("./models/catalog.json").then((r) => r.json()),
          fetch("./models/reports.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
        ]);
      return { adoptionModel, textModel, fraudModel, labels, catalog, reports };
    })();
  }
  return corePromise;
}

// Photo ONNX model is loaded separately so the rest of the app is instant.
let photoPromise: Promise<{
  ort: typeof import("onnxruntime-web");
  session: import("onnxruntime-web").InferenceSession;
  heads: PhotoHeads;
}> | null = null;

export async function loadPhotoEngine() {
  if (!photoPromise) {
    photoPromise = (async () => {
      const [ort, headsResp] = await Promise.all([
        import("onnxruntime-web"),
        fetch("./models/photo_heads.json"),
      ]);
      if (!headsResp.ok) throw new Error("photo_heads.json missing");
      const heads: PhotoHeads = await headsResp.json();
      // Configure WASM paths from CDN so Vite doesn't fail bundling large .wasm files if needed,
      // falling back cleanly to default.
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create("./models/photo_backbone.onnx", {
        executionProviders: ["wasm"],
      });
      return { ort, session, heads };
    })();
  }
  return photoPromise;
}

export async function analyzePhoto(source: Blob | HTMLImageElement): Promise<PhotoAnalysis> {
  const { ort, session, heads } = await loadPhotoEngine();
  const tensorData = await fileToTensor(source);
  const input = new ort.Tensor("float32", tensorData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  const outputs = await session.run({ image: input });
  const embed = outputs.embed.data as Float32Array;
  const petProb = Number((outputs.pet_prob.data as Float32Array)[0]);
  return scoreEmbedding(embed, petProb, heads);
}
