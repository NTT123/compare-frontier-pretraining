// Figure 1 of Anthropic's post "Measuring model capabilities for pacing the frontier", read off the charts in
// https://www.anthropic.com/research/measuring-capabilities-pacing-frontier
// Losses and months are the values the post gives for each point; t is the point's position on its date axis, in years.
// Read by docs/figure1.js.
window.FIGURE1 = {
 "source": "https://www.anthropic.com/research/measuring-capabilities-pacing-frontier",
 "xmin": 2022,
 "xmax": 2027.5,
 "panels": [
  {
   "title": "Anthropic",
   "subtitle": "Pretraining loss over time",
   "ylabel": "Loss on Anthropic's codebase (log scale)",
   "xlabel": "Date",
   "ymin": 0.21,
   "ymax": 0.32,
   "ticks": [0.22, 0.24, 0.26, 0.28, 0.3, 0.32],
   "labels": {
    "Claude 1": "above",
    "Claude 3 Opus": "above",
    "3.5 Sonnet": "below",
    "Opus 4": "above",
    "Mythos Preview": "below-left"
   },
   "series": [
    {
     "name": "Released, lowest loss so far",
     "style": "clay-line",
     "points": [
      { "name": "Claude 1", "loss": 0.313, "date": "Mar 2023", "t": 2023.199 },
      { "name": "Claude 2", "loss": 0.308, "date": "Jul 2023", "t": 2023.522 },
      { "name": "Claude 3 Opus", "loss": 0.295, "date": "Feb 2024", "t": 2024.161 },
      { "name": "3.5 Sonnet", "loss": 0.279, "date": "Jun 2024", "t": 2024.453 },
      { "name": "3.6 Sonnet", "loss": 0.279, "date": "Oct 2024", "t": 2024.776 },
      { "name": "3.7 Sonnet", "loss": 0.279, "date": "Feb 2025", "t": 2025.13 },
      { "name": "Opus 4", "loss": 0.269, "date": "May 2025", "t": 2025.379 },
      { "name": "Opus 4.1", "loss": 0.269, "date": "Jul 2025", "t": 2025.571 },
      { "name": "Opus 4.5", "loss": 0.264, "date": "Nov 2025", "t": 2025.882 },
      { "name": "Opus 4.6", "loss": 0.264, "date": "Jan 2026", "t": 2026.062 },
      { "name": "Mythos Preview", "loss": 0.25, "date": "Apr 2026", "t": 2026.242 },
      { "name": "Fable 5", "loss": 0.25, "date": "Jun 2026", "t": 2026.41 },
      { "name": "Fable 5.1", "loss": 0.248, "date": "Aug 2026", "t": 2026.596 },
      { "name": "Opus 5.5", "loss": 0.243, "date": "Sep 2026", "t": 2026.683 },
      { "name": "Fable 5.2", "loss": 0.237, "date": "Sep 2026", "t": 2026.72 }
     ]
    },
    {
     "name": "Other released models",
     "style": "clay-hatch",
     "points": [
      { "name": "Sonnet 4.5", "loss": 0.27, "date": "Sep 2025", "t": 2025.72 },
      { "name": "Opus 4.7", "loss": 0.259, "date": "Apr 2026", "t": 2026.273 },
      { "name": "Opus 4.8", "loss": 0.258, "date": "May 2026", "t": 2026.373 },
      { "name": "Opus 5", "loss": 0.255, "date": "Jul 2026", "t": 2026.534 }
     ]
    },
    {
     "name": "Internal models",
     "style": "ring",
     "points": [
      { "name": "Internal model Aug 2026", "loss": 0.238, "date": "Aug 2026", "t": 2026.596 },
      { "name": "Internal model Sep 2026", "loss": 0.231, "date": "Sep 2026", "t": 2026.727 },
      { "name": "Internal model Nov 2026", "loss": 0.225, "date": "Nov 2026", "t": 2026.857 }
     ]
    }
   ]
  },
  {
   "title": "OpenAI",
   "subtitle": "Pretraining loss over time",
   "ylabel": "Loss on OpenAI's codebase (log scale)",
   "xlabel": "Release or evaluation date",
   "ymin": 0.7,
   "ymax": 1.0,
   "ticks": [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
   "labels": {
    "GPT-3.5": "above-right",
    "GPT-4": "above",
    "GPT-4.5": "below",
    "GPT-5 / 5.1": "above-right",
    "GPT-6.2 Astra": "below"
   },
   "series": [
    {
     "name": "Released models",
     "style": "gray-line",
     "points": [
      { "name": "GPT-3.5", "loss": 0.987, "date": "Mar 2022", "t": 2022.205 },
      { "name": "GPT-4", "loss": 0.913, "date": "Mar 2023", "t": 2023.205 },
      { "name": "GPT-4 Turbo", "loss": 0.909, "date": "Nov 2023", "t": 2023.87 },
      { "name": "GPT-4o / o1", "loss": 0.904, "date": "May 2024", "t": 2024.366 },
      { "name": "GPT-4.5", "loss": 0.876, "date": "Feb 2025", "t": 2025.118 },
      { "name": "GPT-4.1 / o3", "loss": 0.902, "date": "Apr 2025", "t": 2025.286 },
      { "name": "GPT-5 / 5.1", "loss": 0.893, "date": "Aug 2025", "t": 2025.621 },
      { "name": "GPT-5.2", "loss": 0.888, "date": "Dec 2025", "t": 2025.95 },
      { "name": "GPT-5.3-Codex / 5.4", "loss": 0.871, "date": "Feb 2026", "t": 2026.118 },
      { "name": "GPT-5.5", "loss": 0.848, "date": "Apr 2026", "t": 2026.286 },
      { "name": "GPT-5.6 Sol", "loss": 0.828, "date": "Jul 2026", "t": 2026.534 },
      { "name": "GPT-6 Astra", "loss": 0.783, "date": "Sep 2026", "t": 2026.702 },
      { "name": "GPT-6.2 Astra", "loss": 0.761, "date": "Nov 2026", "t": 2026.863 }
     ]
    },
    {
     "name": "Unreleased internal model",
     "style": "ring",
     "points": [
      { "name": "Unreleased model", "loss": 0.732, "date": "Nov 2026", "t": 2026.863 }
     ]
    }
   ]
  }
 ]
};
