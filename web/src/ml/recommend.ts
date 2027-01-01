// Transparent client-side donor recommender combining urgency, funding gap, and preferences.
export interface CatalogPet {
  id: string;
  name: string;
  type: number; // 1 dog, 2 cat
  breed: string;
  breed_id?: number;
  age_months: number;
  gender: number;
  color1?: number;
  fur_length?: number;
  maturity_size?: number;
  state: string;
  state_id?: number;
  vaccinated: number;
  dewormed: number;
  sterilized: number;
  health: number;
  fee?: number;
  photo_amt: number;
  description: string;
  image: string;
  exp_days: number;
  daily_cost_rm: number;
  med_gap_rm: number;
  goal_rm: number;
  raised_rm: number;
  paw_score: number;
  is_senior: boolean;
  is_urgent: boolean;
}

export interface DonorPrefs {
  species: "all" | "dog" | "cat";
  focus: "balanced" | "urgent" | "senior" | "almost_funded";
}

export interface RankedPet extends CatalogPet {
  matchScore: number;
  reason: string;
}

export function rankPets(pets: CatalogPet[], prefs: DonorPrefs): RankedPet[] {
  const filtered = pets.filter((p) => {
    if (prefs.species === "dog") return p.type === 1;
    if (prefs.species === "cat") return p.type === 2;
    return true;
  });

  return filtered
    .map((p) => {
      const progress = Math.min(1, p.raised_rm / Math.max(1, p.goal_rm));
      const urgency = Math.min(1, p.exp_days / 110) * 0.7 + (p.health >= 2 ? 0.3 : 0);
      const senior = p.age_months >= 60 ? 1 : p.age_months >= 24 ? 0.4 : 0.1;
      const gapUrgency = progress >= 0.55 && progress < 0.98 ? 1 : 0.3 * (1 - progress);

      let score = 0;
      let reason = "Balanced impact pick";
      if (prefs.focus === "urgent") {
        score = urgency * 0.75 + (1 - progress) * 0.25;
        reason = p.health >= 2 ? "Needs medical support" : `Est. ${Math.round(p.exp_days)} days to adopt`;
      } else if (prefs.focus === "senior") {
        score = senior * 0.65 + urgency * 0.35;
        reason = p.age_months >= 60 ? "Senior pet needing extra care" : `Age ${p.age_months} mo`;
      } else if (prefs.focus === "almost_funded") {
        score = gapUrgency * 0.7 + urgency * 0.3;
        reason = `${Math.round(progress * 100)}% funded — close to goal`;
      } else {
        score = urgency * 0.55 + (1 - progress) * 0.3 + (p.med_gap_rm > 0 ? 0.15 : 0);
        reason = p.med_gap_rm > 0 ? `Covers RM ${p.med_gap_rm} medical gap` : `Est. ${Math.round(p.exp_days)}d stay`;
      }
      return { ...p, matchScore: Math.round(score * 100), reason };
    })
    .sort((a, b) => b.matchScore - a.matchScore);
}
