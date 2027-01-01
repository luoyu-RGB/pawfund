# PawFund — Browser-Side AI Fundraising for Shelters

Submission for the **PetFinder.my – AI Fur Good** Kaggle Research Hackathon.

PawFund helps PetFinder.my, animal shelters, and individual rescuers turn any pet photo and listing into an evidence-based, shareable sponsorship campaign—while keeping **AI inference and hosting cost at \$0.00 / 1,000 active users**.

## Key Features
- **Rescuer Studio**: Upload a photo and fill a pet profile. All models run client-side in your browser:
  - **On-device Vision (ONNX Runtime Web)**: Scores photo appeal (Pawpularity), detects dog/cat & pet confidence, and flags composition issues (blur, eyes, face framing, occlusion, collage).
  - **Adoption-Speed Forecast (LightGBM + TF-IDF Ridge)**: Predicts the 5-class adoption-speed distribution (`0` same day → `4` 100+ days) and highlights text signals pushing adoption faster or slower.
  - **Evidence-Based Fundraising Goal**: Converts predicted days-in-care × daily shelter care cost + missing medical items into a justified target (MYR & USD) and generates a shareable sponsorship page preview.
- **Donor Feed**: Transparent client-side recommender ranking starter-dataset pets by urgency, medical gap, senior status, or almost-funded momentum.
- **Bot & Abuse Shield**: Interactive LightGBM abuse detector (synthetic benchmark) distinguishing bot floods, card-testing micro-spam, and self-referral rings from legitimate viral spikes.
- **Models & Cost**: Validation summaries and unit-economics breakdown.

## Repository Layout
- `src/` — Training, evaluation, ONNX export, catalog builder, and report bundler scripts.
- `notebooks/` — Public reproducible Kaggle Notebook (`pawfund_pipeline.ipynb`).
- `web/` — Static Vite + React + TypeScript + `onnxruntime-web` web app.
- `artifacts/` — Validation reports, OOF predictions, and Python/JS parity golden vectors.

## Data & Ethics
- Uses only the provided Kaggle starter datasets (`petfinder-adoption-prediction` and `petfinder-pawpularity-score`) plus documented synthetic transaction logs for the abuse detector.
- Never scrapes or queries the live PetFinder.my website or APIs.
- All donation checkouts in the demo are simulated.

## Reproducibility
```bash
# Train & evaluate models
python src/embed.py mobilenetv3_large_100 efficientnet_b0
python src/train_photo.py
python src/export_onnx.py
python src/train_adoption.py
python src/train_fraud.py
python src/build_catalog.py
python src/build_reports.py

# Verify JS/Python numerical parity & build web app
node web/tests/parity.ts
cd web && npm install && npm run build
```

## License
- Code & models: **MIT License**
- Writeup & documentation: **CC BY 4.0**
