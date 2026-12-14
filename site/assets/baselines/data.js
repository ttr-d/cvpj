// Scores for section 02 (baseline model testing). Copied from report/web/data.js (made by report/make_figures.py from bench/eval/summary_*.csv); do not edit by hand.
const BASELINE_DATA = {
 "original_text": 0.92,
 "original_video_text": 0.9,
 "original_flip": 0.32,
 "image_models": [
  {
   "id": "magenta",
   "name": "Magenta",
   "text": 0.186,
   "style": 0.237,
   "sec": 0.03
  },
  {
   "id": "aesfa",
   "name": "AesFA",
   "text": 0.578,
   "style": 0.193,
   "sec": 0.033
  },
  {
   "id": "samam",
   "name": "SaMam",
   "text": 0.429,
   "style": 0.193,
   "sec": 16
  },
  {
   "id": "stylegallery",
   "name": "StyleGallery",
   "text": 0.292,
   "style": 0.164,
   "sec": 16.4
  },
  {
   "id": "flux2klein",
   "name": "FLUX.2 klein",
   "text": 0.751,
   "style": 0.174,
   "sec": 4.4
  },
  {
   "id": "qwenimage21",
   "name": "Qwen-Image-2.1",
   "text": 0.907,
   "style": 0.142,
   "sec": 8.2
  },
  {
   "id": "qie2511",
   "name": "QIE-2511",
   "text": 0.927,
   "style": 0.092,
   "sec": 42
  },
  {
   "id": "qie2509",
   "name": "QIE-2509",
   "text": 0.866,
   "style": 0.086,
   "sec": 27.6
  },
  {
   "id": "telestylev2",
   "name": "TeleStyleV2*",
   "text": 0.216,
   "style": 0.096,
   "sec": 31.3
  }
 ],
 "crops": {
  "black_zigzag": [
   {
    "id": "magenta",
    "name": "Magenta",
    "sec": 0.03,
    "text": 0.0,
    "style": 0.3
   },
   {
    "id": "aesfa",
    "name": "AesFA",
    "sec": 0.033,
    "text": 0.03,
    "style": 0.25
   },
   {
    "id": "flux2klein",
    "name": "FLUX.2 klein",
    "sec": 4.4,
    "text": 0.29,
    "style": 0.27
   },
   {
    "id": "qwenimage21",
    "name": "Qwen-Image-2.1",
    "sec": 8.2,
    "text": 0.75,
    "style": 0.18
   },
   {
    "id": "qie2511",
    "name": "QIE-2511",
    "sec": 42,
    "text": 0.94,
    "style": 0.1
   }
  ],
  "pink_zigzag": [
   {
    "id": "magenta",
    "name": "Magenta",
    "sec": 0.03,
    "text": 0.07,
    "style": 0.27
   },
   {
    "id": "aesfa",
    "name": "AesFA",
    "sec": 0.033,
    "text": 0.75,
    "style": 0.19
   },
   {
    "id": "flux2klein",
    "name": "FLUX.2 klein",
    "sec": 4.4,
    "text": 0.94,
    "style": 0.15
   },
   {
    "id": "qwenimage21",
    "name": "Qwen-Image-2.1",
    "sec": 8.2,
    "text": 0.99,
    "style": 0.09
   },
   {
    "id": "qie2511",
    "name": "QIE-2511",
    "sec": 42,
    "text": 0.91,
    "style": 0.08
   }
  ]
 },
 "video": [
  {
   "id": "ditto",
   "name": "Ditto",
   "text": 0.77,
   "style": 0.11,
   "flip": 0.53,
   "sec": 10.7
  },
  {
   "id": "sveet",
   "name": "SVEET",
   "text": 0.6,
   "style": 0.09,
   "flip": 0.83,
   "sec": 0.55
  },
  {
   "id": "telestyle_video",
   "name": "TeleStyle-Video",
   "text": 0.52,
   "style": 0.15,
   "flip": 0.41,
   "sec": 3.3
  },
  {
   "id": "bernini13b",
   "name": "Bernini-R",
   "text": 0.26,
   "style": 0.13,
   "flip": 0.13,
   "sec": 21
  },
  {
   "id": "magenta_frames",
   "name": "Magenta (per frame)",
   "text": 0.1,
   "style": 0.21,
   "flip": 0.14,
   "sec": 0.038
  },
  {
   "id": "stylemaster",
   "name": "StyleMaster",
   "text": 0.07,
   "style": 0.06,
   "flip": 0.47,
   "sec": 12.9
  }
 ]
};
