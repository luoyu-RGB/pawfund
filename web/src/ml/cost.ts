// Cost & fundraising goal estimator grounded in predicted days-in-care distribution.
// Representative days per AdoptionSpeed class (documented in notebook & writeup):
// 0 = same day (0.5d), 1 = 1-7d (4d), 2 = 8-30d (19d), 3 = 31-90d (60d), 4 = 100+d (150d)
export const SPEED_DAYS = [0.5, 4.0, 19.0, 60.0, 150.0] as const;
export const SPEED_LABELS = [
  "Same day",
  "1–7 days",
  "8–30 days",
  "31–90 days",
  "100+ days",
] as const;

export interface CareProfile {
  type: 1 | 2; // 1 Dog, 2 Cat
  vaccinated: number; // 1 Yes, 2 No, 3 Not Sure
  dewormed: number;
  sterilized: number;
  health: number; // 1 Healthy, 2 Minor Injury, 3 Serious Injury
}

export interface GoalBreakdown {
  expectedDays: number;
  lowDays: number;
  highDays: number;
  dailyCostRm: number;
  boardingRm: number;
  medicalItems: { label: string; amountRm: number }[];
  medicalTotalRm: number;
  goalRm: number;
  goalUsd: number;
  suggestedTiers: { amountRm: number; label: string }[];
}

const RM_TO_USD = 0.22;

export function estimateGoal(proba: number[], care: CareProfile): GoalBreakdown {
  const expectedDays = proba.reduce((s, p, i) => s + p * SPEED_DAYS[i], 0);
  // Compute rough 25th–75th percentile range from discrete CDF
  let cdf = 0;
  let lowDays: number = SPEED_DAYS[0];
  let highDays: number = SPEED_DAYS[4];
  let gotLow = false;
  for (let i = 0; i < 5; i++) {
    cdf += proba[i];
    if (!gotLow && cdf >= 0.25) { lowDays = SPEED_DAYS[i]; gotLow = true; }
    if (cdf >= 0.75) { highDays = SPEED_DAYS[i]; break; }
  }

  // Conservative Malaysian shelter care cost estimates (MYR / day)
  const dailyCostRm = care.type === 1 ? 12.0 : 7.5;
  const boardingRm = Math.round(expectedDays * dailyCostRm);

  const medicalItems: { label: string; amountRm: number }[] = [];
  if (care.vaccinated !== 1) medicalItems.push({ label: "Core vaccination", amountRm: 65 });
  if (care.dewormed !== 1) medicalItems.push({ label: "Deworming & flea treatment", amountRm: 25 });
  if (care.sterilized !== 1) {
    medicalItems.push({
      label: care.type === 1 ? "Neutering / spaying (dog)" : "Neutering / spaying (cat)",
      amountRm: care.type === 1 ? 180 : 110,
    });
  }
  if (care.health === 2) medicalItems.push({ label: "Minor injury vet care", amountRm: 250 });
  if (care.health === 3) medicalItems.push({ label: "Serious injury / surgery fund", amountRm: 600 });

  const medicalTotalRm = medicalItems.reduce((s, it) => s + it.amountRm, 0);
  const raw = boardingRm + medicalTotalRm;
  const goalRm = Math.max(80, Math.min(3500, Math.round(raw / 10) * 10));
  const goalUsd = Math.round(goalRm * RM_TO_USD);

  const mealsDays = Math.max(1, Math.round(25 / dailyCostRm));
  const suggestedTiers = [
    { amountRm: 25, label: `~${mealsDays} days of food & care` },
    { amountRm: 65, label: "1 core vaccination" },
    { amountRm: care.type === 1 ? 180 : 110, label: "Full spay / neuter sponsorship" },
  ];

  return {
    expectedDays: Math.round(expectedDays * 10) / 10,
    lowDays,
    highDays,
    dailyCostRm,
    boardingRm,
    medicalItems,
    medicalTotalRm,
    goalRm,
    goalUsd,
    suggestedTiers,
  };
}
