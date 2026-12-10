# Image-to-Soundscape: Revised Research Blueprint

Dec 10, 2026 · @Gunnu Hemanth

## Review verdict on the current blueprint

The direction is right, but the research claim isn't. The engineering instincts are sound: build a modular prototype first, use pretrained models, set baselines, and keep "visible" separate from "sounding". The blueprint says the image → reasoning → audio pipeline "remains the focus" as if it were unexplored, and that is out of date. Published systems already do VLM-caption → text-to-audio, CLIP → CLAP mapping, and LLM reasoning before audio generation (next section). The project needs a narrower claim it can test.

| Keep | Change |
| --- | --- |
| Modular pipeline with a pretrained text-to-audio backend | Drop the CNN model list (ResNet, DenseNet, EfficientNet…). A closed-vocabulary multilabel classifier needs labelled training data you don't have, and an open-vocabulary VLM will beat it with no training. |
| Baselines A/B/C | Baseline B (classifier → mapping) is weaker than A by design. Replace it with strong external baselines such as MMAudio and V2A-Mapper. |
| "Visual presence ≠ acoustic certainty" | Turn this from a caveat into the main research question, with a metric attached (silent-object hallucination rate). |
| Per-stage evaluation plus a human study | "CLAP similarity" can't score image vs audio: CLAP aligns audio with *text*. Use ImageBind score, audio-tagger event recall and human 2AFC tests. |
| Dataset caution | AudioCaps, WavCaps and Clotho have no images, so they can't train or test an image-to-audio pipeline. VGGSound (video frames) and ImageHear are the real sources. |
| Phase 1 literature work | Your review paper on shared vision–audio embeddings already covers RQ1–RQ3. The missing reading is the *generation* literature from 2023–2026. |

Two smaller problems:

- **The JSON comments repeat the error the plan warns about.** A visible announcement speaker is evidence that announcements *might* happen occasionally, not that the audio will be "lengthy" and "high intensity". Tracks are right to stay silent. But a still image rarely shows whether the train is moving, so the planner should output a *probability* of sounding, not yes/no.
- **Ten deliverables is too many for two students.** Aim for one paper with one claim, one small benchmark and one codebase.

## Prior work to position against

The generation side of this project has been studied a lot since 2023. Every system below is either a baseline or something you have to say how you differ from.

| Work | What it does | What it means for you |
| --- | --- | --- |
| [Im2Wav](https://arxiv.org/abs/2211.03089) (ICASSP 2023) | Open-domain image-to-audio generation conditioned on CLIP features; introduced the ImageHear benchmark | Report results on ImageHear |
| [V2A-Mapper](https://arxiv.org/abs/2308.09300) (AAAI 2024) | Trains one small mapper from CLIP image space to CLAP space, then generates with AudioLDM | The "shared embedding" route your review paper motivates. It's cheap to reproduce, so it makes a good baseline |
| [SonicVisionLM](https://arxiv.org/abs/2401.04394) (CVPR 2024) | VLM describes the visual events, then text-to-audio generates them | This is essentially your Baseline A, so you can't claim it as new |
| [MMAudio](https://arxiv.org/abs/2412.15322) (CVPR 2025) | Video + text → audio, trained jointly on audio-visual and audio-text data with flow matching. The smallest model is 157M parameters | The strongest open baseline. Feed it a still frame as a static video |
| [ThinkSound](https://arxiv.org/abs/2506.21448) (NeurIPS 2025) | A multimodal LLM writes chain-of-thought audio plans that guide generation and editing; released the AudioCoT dataset | The closest match to your "acoustic planner". Your planner has to differ from it clearly |
| [SS2A](https://ojs.aaai.org/index.php/AAAI/article/view/39297/43258) (AAAI 2026) | Sound-source-aware image-to-audio; built VGGS3, 106K single-source image–audio pairs filtered from VGGSound | Object-level conditioning is already active. VGGS3 is useful test data |
| [VABench](https://arxiv.org/abs/2512.09299) (CVPR 2026) | Benchmark for joint audio-video generation, including image-to-audio-video | A source of evaluation dimensions and metrics |

**Where the space is still open:**

1. **Still images, not video.** Most recent systems (MMAudio, ThinkSound) are built for video, where motion tells you what is making sound. A single frame removes that cue. Uncertainty about what is actually sounding is the defining problem for images, and it gets little attention.
2. **Silent-object hallucination.** Nobody reports how often systems generate sounds for objects that are visible but plausibly silent, such as a parked car, a stationary train or a closed laptop.
3. **Explicit, editable, layered scene plans.** A plan that lists background, texture and event layers with timing and gain, rendered layer by layer, is controllable in a way a single prompt or embedding isn't. That matters for the game and VR use cases.

Run a fresh literature search in week 1. Papers in this area appear monthly, and anything from 2026 that targets still images directly changes your claim.

## Research question and hypotheses

**Research question:** Given a single still image, does an explicit acoustic plan help? The plan separates visible objects from sounding ones and is rendered as a layered mix. The comparison is against (a) a VLM caption fed to text-to-audio and (b) end-to-end image/video-to-audio models. Does the plan produce soundscapes that are more faithful and more plausible?

1. **H1 — Fewer hallucinated sounds.** Reasoning about sounding state cuts the silent-object hallucination rate compared with the caption baseline, using the same audio backend.
2. **H2 — Better event coverage.** Rendering each layer separately and mixing them raises event recall compared with one long prompt, because text-to-audio models drop events from long prompts.
3. **H3 — Listeners prefer it.** In pairwise tests, people prefer planned outputs over the caption baseline. Planned outputs match the image at least as well as MMAudio.

**Claimed contributions (pick what the results support):**

- A planner and an open JSON schema for still-image acoustic scenes.
- A small benchmark of about 300 still images, each annotated with *expected*, *plausible* and *implausible* sound events.
- Two metrics: event recall and silent-object hallucination rate.

The benchmark and metrics can be published even if H2 or H3 fails. That's what makes this a safe student project rather than an all-or-nothing bet.

## Revised architecture

The pipeline has five stages, and version 1 trains nothing. Every stage writes its output to JSON so each one can be evaluated and debugged separately.

1. **Perceive.** An open VLM (for example a 4-bit Qwen-VL model on a free Colab or Kaggle GPU) outputs structured JSON. The JSON covers scene type, indoor or outdoor, rough room size, weather and time of day, crowd density, and each entity with *state cues* such as motion blur, open mouth, doors open, wet road or lights on. Leave out an object detector in v1 and add one only if counts or positions turn out to matter.
2. **Plan.** The acoustic planner turns the perception JSON into layers. Each layer has a sounding probability, a role (bed, texture or event), a gain, timing, and the visual evidence it relies on. The schema is in the next section.
3. **Render.** Each layer is generated separately by a fixed text-to-audio backend. Candidates are Stable Audio Open, AudioLDM 2, Tango 2 or MMAudio in text mode; pick the one that sounds best on your first 30 images. The layers are then mixed according to the plan: gains, event onsets, fades, and one shared convolution reverb chosen by room size so the layers sound like the same space. A single-prompt mode is kept for the ablation.
4. **Verify (optional loop).** An audio tagger (PANNs CNN14 or BEATs) checks that each planned event can be heard in its layer. A layer that fails is regenerated, up to 3 tries. The check is cheap and directly targets event recall.
5. **Output.** A 10 s WAV at 44.1 kHz, loudness-normalised (for example to −23 LUFS), saved with its plan and its tagger report.

Keep the 10 s clip length. It matches VGGSound and most published baselines, so your numbers are comparable.

## Acoustic scene planner

The planner outputs layers with a probability that each one is sounding, rather than a yes/no list of sounds. Every layer has to cite the visual evidence behind it. Here is the railway-station example, corrected:

```json
{
  "scene": {"label": "railway_station", "indoor": true, "room_size": "large", "reverb": "high"},
  "layers": [
    {"event": "station_ambience", "role": "bed", "source": "scene", "p_sounding": 0.95,
     "gain_db": -18, "timing": {"type": "continuous"}, "evidence": "large enclosed hall"},
    {"event": "crowd_chatter", "role": "bed", "source": "people", "p_sounding": 0.90,
     "gain_db": -20, "timing": {"type": "continuous"}, "evidence": "dense crowd on platform"},
    {"event": "footsteps", "role": "texture", "source": "people", "p_sounding": 0.80,
     "gain_db": -24, "timing": {"type": "intermittent", "rate_per_10s": 4}, "evidence": "people walking"},
    {"event": "train_idling", "role": "event", "source": "train", "p_sounding": 0.60,
     "gain_db": -16, "timing": {"type": "continuous"}, "evidence": "doors open, no motion blur"},
    {"event": "pa_announcement", "role": "event", "source": "announcement_speaker", "p_sounding": 0.30,
     "gain_db": -14, "timing": {"type": "once", "start_s": 5.0, "dur_s": 3.0}, "evidence": "speaker visible, no cue it is active"}
  ],
  "excluded": [
    {"source": "railway_tracks", "reason": "only sound when a train moves over them; train appears stationary"},
    {"source": "platform", "reason": "no sound of its own"}
  ]
}
```

**Roles.** A *bed* is a continuous background such as ambience or room tone. A *texture* is a repeated small sound such as footsteps or birds. An *event* is a distinct foreground sound such as a horn, a bark or an announcement.

**Turning probability into audio.** There are two modes to compare. *Threshold* includes a layer when p\_sounding is at least 0.5. *Sample* includes each layer with probability p\_sounding. Sampling gives several different but plausible soundscapes per image, which fits the blueprint's own point that one image has many valid audios.

**Planners to compare:**

1. **Rule-based (v0).** A hand-written table from entity to candidate AudioSet events, each with a prior sounding probability, adjusted by state cues. This is cheap, transparent and the ablation reference.
2. **LLM planner (v1).** An LLM given the perception JSON and a few worked examples, with output constrained to the schema and to an AudioSet-derived event vocabulary. The `evidence` field is required, so every sound is tied to something in the image.

**How this differs from ThinkSound.** ThinkSound's reasoning is free-form chain-of-thought for video. This planner produces an explicit, probabilistic, editable layer plan for still images, and it is rendered layer by layer. A game designer could edit the JSON directly.

Announcements are speech, which the blueprint ruled out. Treat them as "unintelligible PA announcement" texture; text-to-audio models produce babble-like speech anyway.

## Data and benchmarks

Version 1 needs evaluation data, not training data. The one dataset you build yourselves is the still-image benchmark.

| Dataset | Has images? | Use |
| --- | --- | --- |
| VGGSound | Yes (video frames) | Take the middle frame of each test clip to get image–audio pairs. Use about 1,000 for automatic metrics, with the real audio as reference. Many YouTube links are dead, so report how many clips you actually got |
| VGGS3 (from SS2A) | Yes | Single-source subset; clean checks of object → sound |
| ImageHear (Im2Wav) | Images only | Out-of-domain image-to-audio benchmark; report on it for comparability |
| AudioSet ontology | No | Event vocabulary for the planner and the tagger |
| AudioCaps, WavCaps, Clotho | No | Not needed. They matter only if you later fine-tune a text-to-audio model or CLAP |
| **Your benchmark** | Yes | The main contribution (below) |

**The still-image benchmark.** It has about 300 images across about 15 environments: stations, streets, kitchens, forests, beaches, offices, construction sites and so on. Images come from CC-licensed sources such as Wikimedia Commons or Openverse, or from your own photos. Each one is labelled by two annotators:

- **Expected:** events almost certainly audible.
- **Plausible:** events that may or may not be audible, like the PA announcement.
- **Implausible:** events tied to a visible but silent object, such as an engine for a parked car or rattling tracks under a stationary train.

At least a third of the images should be deliberately tricky: silent objects, stationary vehicles, empty rooms. Report inter-annotator agreement (Cohen's kappa) on the expected and implausible labels.

## Evaluation protocol

Each hypothesis gets its own metric, and a human study is the final judge.

| Question | Metric | How |
| --- | --- | --- |
| Does the audio contain the expected events? (H2) | Event recall | Run an audio tagger (PANNs or BEATs) on the output and compare with the benchmark's *expected* labels |
| Does it invent sounds for silent objects? (H1) | Silent-object hallucination rate | Share of *implausible* labels the tagger detects in the output |
| Did the renderer follow the plan? | Plan adherence | Tagger output per layer and for the final mix vs the plan |
| Does the audio match the image? | ImageBind score | Cosine similarity of image and audio embeddings, as MMAudio reports. Don't score with CLAP on the VLM caption: that rewards the caption baseline for agreeing with itself |
| Is it realistic audio? | FAD, KL | On the VGGSound subset only, against real audio. These need hundreds of clips to be stable |
| What do people think? (H3) | Pairwise preference, 2AFC, MOS | About 20 listeners × 30 items. **2AFC:** play the audio and ask which of 4 images it belongs to. **Pairwise:** ask which clip fits the image better. **MOS:** rate realism from 1 to 5 |
| Is it practical? | Seconds per clip, peak GPU memory | Log both on the same GPU |

Check the tagger before you rely on it. Run it on real VGGSound clips. If its recall on real audio is poor, the event metrics mean little, so back them with human labels on a 50-clip subset.

## Baselines and ablations

Keep the text-to-audio backend the same for the caption baseline and every planned system. That way any difference comes from the planning, not from the generator.

| ID | System | Role |
| --- | --- | --- |
| R | Real VGGSound audio (VGGSound frames only) | Reference ceiling |
| B1 | VLM caption → text-to-audio (SonicVisionLM-style) | Main baseline, the blueprint's Baseline A |
| B2 | V2A-Mapper-style CLIP → CLAP mapping, or the Im2Wav checkpoint | The embedding route |
| B3 | MMAudio with the still frame repeated as a static video, no text | Strongest open end-to-end baseline |
| P1 | Plan → one combined prompt | Tests planning alone |
| P2 | Plan → layered render + mix | Tests H2 |
| P3 | P2 + verify loop | Tests whether self-checking pays off |

**Ablations on P2:**

- *No sounding-state reasoning*: every detected object sounds. This is the direct test of H1.
- Rule-based vs LLM planner.
- Threshold vs sampling.
- With vs without the shared reverb.

If B3 already beats everything on match and realism, the paper isn't dead. The contribution moves to the benchmark, the hallucination analysis and the editable plan, which MMAudio can't offer.

## Execution plan: build, break, tune

Don't commit to a final design yet. Each stage asks one question, builds the smallest thing that answers it, tries to break it, and ends when you can explain the result, however long that takes. The architecture above is a starting hypothesis. Your results decide what survives.

### How every experiment runs

1. **Question.** Write one sentence, such as "Do text-to-audio models drop events when a prompt lists more than 3?"
2. **Prediction.** Write down what you expect *before* running it. A wrong prediction is where the learning is.
3. **Smallest test.** Use 5–30 inputs, change one variable, and fix the seeds (or run 3 seeds when variance matters).
4. **Listen first, measure second.** Listen to every output before you look at any number, and keep notes on what you heard.
5. **Break it.** Feed it the inputs most likely to fail: silent objects, cluttered scenes, unusual places.
6. **Write the finding.** Add a short lab-notebook entry: question, setup, what happened, why you think it happened, what you'll do next.

### Stages

0. **Build the instruments.** Set up a repo where every run saves its config, inputs, intermediate JSON, audio and notes. Make a simple HTML listening page that shows each image with its audio players side by side. Fix a **probe set** of 30 images that never changes: 10 single-source, 10 multi-source and 10 "silent traps" (parked cars, a stationary train, an empty classroom). *Done when:* any run can be replayed and listened to in one click.
1. **Understand the generators, with no images involved.** Prompt 2–3 text-to-audio models directly. Test single events, then 2, 3 and 5 events in one prompt, to find where events start disappearing. Test wording sensitivity, seed variance, ambience vs discrete events, and loudness balance. *Done when:* you can predict how a given prompt will fail before you run it.
2. **Understand the measuring tools.** Run the audio tagger on real VGGSound clips and on generated audio. Check whether ImageBind ranks the correct image above wrong ones for real audio. *Done when:* you know which metrics you trust and which ones only add noise.
3. **Run the existing systems and build a failure taxonomy.** Run B1 (caption → text-to-audio) and B3 (MMAudio) on the probe set. Sort every failure by ear into categories: missing event, sound invented for a silent object, wrong space or reverb, wrong intensity, poor audio quality, temporal mess. *Done when:* you have a ranked list of the failures that actually happen. **This list decides what the project fixes.**
4. **Understand perception.** Ask the vision-language model what it sees in the probe set, especially state cues: is the train moving, is the person speaking, is the window open? Score its answers by hand. *Done when:* you know which state cues it reads reliably and which it guesses.
5. **Oracle experiments, the key decision point.** Hand-write *perfect* plans for the probe set and render them as one prompt and as layers. This sets the ceiling for planning: if perfect plans don't beat B1 and B3, an automatic planner won't either. *Done when:* you know whether planning helps, and which rendering helps more.
6. **Automatic planner.** Build the rule-based planner, then the LLM planner, and compare both with your oracle plans. *Done when:* you can say where each planner goes wrong and why.
7. **Tune rendering.** Work on layering, gains, the shared reverb, and bed-plus-events vs full layering. Use blind A/B listening between the two of you. *Done when:* changes stop producing improvements you can hear.
8. **Scale up.** Build the 300-image benchmark, run the full evaluation and the human study, then write the paper. Do this only after stages 3–7 give stable answers.

### Find which stage caused each error

When an output is wrong, swap in a hand-made correct version at one stage at a time:

| Swap in | If the output becomes right, the error was in |
| --- | --- |
| Hand-written perception JSON | Perception |
| Hand-written plan | Planning |
| A different seed, or a layer regenerated | Rendering |

Use this every time something fails. It tells you which module to work on next, rather than tuning everything at once.

### When to change direction

- After stage 3: if B3 has almost no hallucination or missing-event failures, your problem is smaller than expected. Move the focus to whichever failure type is most common.
- After stage 5: if oracle plans don't help, drop automatic planning as the contribution. Lead with the failure taxonomy, the benchmark and the metrics instead.
- At any point: if a new paper solves your main failure type, keep the instruments and move to the next failure on the list.

## Risks and fallbacks

| Risk | Early signal | Fallback |
| --- | --- | --- |
| Layered mixes sound pasted together | P2 loses to P1 on realism in blind listening | Generate the bed from the full scene prompt and layer only foreground events over it, with the shared reverb |
| The tagger misses events in generated audio | Low recall on real VGGSound clips | Use human event labels on a 50-clip subset as the main metric |
| GPU limits (free tiers) | VLM or generator won't fit or is too slow | Use 4-bit VLMs, the smallest MMAudio (157M), 16 kHz models, and batch overnight |
| VGGSound links have gone dead | Fewer clips download than expected | Report the count you got; ImageHear and your own benchmark don't depend on it |
| The LLM planner invents sounds | Layers with weak or generic evidence | Required evidence field, closed event vocabulary, and the rule planner as a fallback |
| A 2026 paper does the same thing | Found in a literature search (repeat one before stage 8) | Lead with the benchmark and the hallucination metric, which are the least likely to overlap |

## Start now: stages 0 and 1

Don't touch images or vision models yet. First build the instruments, then learn how the generators behave on their own.

- [ ] Read SonicVisionLM, V2A-Mapper, MMAudio and ThinkSound, noting each one's failure cases and limitations
- [ ] Set up the repo: one folder per run with config, inputs, outputs, notes
- [ ] Build the HTML listening page (image + audio players side by side)
- [ ] Choose the 30-image probe set: 10 single-source, 10 multi-source, 10 silent traps
- [ ] Get 2–3 text-to-audio models running on a free GPU
- [ ] Experiment 1: one event per prompt, 10 events, 3 seeds each, then listen
- [ ] Experiment 2: the same events combined 2, 3 and 5 per prompt. Where do events start disappearing?
- [ ] Write your first lab-notebook entries before moving to stage 2

## Sources

- [Im2Wav: I Hear Your True Colors](https://arxiv.org/abs/2211.03089)
- [V2A-Mapper](https://arxiv.org/abs/2308.09300)
- [SonicVisionLM](https://arxiv.org/abs/2401.04394)
- [MMAudio](https://arxiv.org/abs/2412.15322)
- [ThinkSound](https://arxiv.org/abs/2506.21448)
- [SS2A / VGGS3](https://ojs.aaai.org/index.php/AAAI/article/view/39297/43258)
- [VABench](https://arxiv.org/abs/2512.09299)

Here is the whole plan, stage by stage, in plain words. What you do, why you do it, and what you know at the end.

## The shape of it

You are not building the final system first. You are building the smallest thing that answers one question, listening to what it produces, breaking it on purpose, and only then deciding what to build next. Each stage ends when you understand something, not when a date arrives. Two decision points (stages 3 and 5) can change what the project is about.

---

## Stage 0 — Build the workbench

Set up the tools you need to do the work reliably. Read the four main papers to see where existing systems fail. Build a repo that logs every run so you can replay it later. Set up compute and know how much GPU memory you have. Build a small HTML page that shows each image next to its audio, because you will listen to hundreds of clips. Pick 30 fixed test images (10 obvious, 10 cluttered, 10 "silent traps" like a parked car), and both of you independently write what each image should and shouldn't sound like.

**At the end:** you can run something, listen to it fast, and compare it against human-agreed labels.

---

## Stage 1 — Learn how text-to-audio models behave, with no images involved

Take 2–3 text-to-audio models (Stable Audio Open, AudioLDM 2, Tango 2, MMAudio in text mode) and prompt them directly. Try single events, then 2, 3 and 5 events in one prompt, to find where they start dropping sounds. Try different wording. Try beds (ambience) vs discrete events. Fix seeds and run each prompt a few times to see variance.

**Why:** the generator is the biggest unknown in your whole pipeline. If it drops events from a 5-item prompt, your planner will have to render each layer separately. If one model handles ambience but not discrete events, that changes which one you pick. You need to know this before you design anything upstream of it.

**At the end:** you can predict how a given prompt will fail before you run it, and you have chosen a default backend.

---

## Stage 2 — Learn whether your measuring tools can be trusted

An audio tagger (PANNs or BEATs) is supposed to tell you which sounds are present in a clip. Run it on real VGGSound audio and check whether it actually detects what's there. Run it on stage 1 outputs and compare its answers with what you heard. Check whether ImageBind, when given real audio, picks the correct image over wrong ones.

**Why:** every automatic number you report later rests on these tools. If the tagger misses half the events in real audio, its recall number on your system means nothing. You decide now which metrics you trust and which ones only add noise.

**At the end:** a short list of trusted metrics.

---

## Stage 3 — Run the existing systems and find out what they actually get wrong

Build Baseline 1 (VLM caption → text-to-audio) and run MMAudio on your 30 probe images. That's 60 clips. Listen to every one and tag each failure by category: missing event, sound invented for a silent object, wrong space (indoor sounds for an outdoor scene), wrong intensity, poor audio quality, bad timing. Count how often each failure type happens.

**This is the first decision point.** The ranked failure list tells you what the project should fix. If MMAudio hallucinates sounds for silent objects in 8 of 30 images, that's a real problem worth attacking. If it only misses that once, the project should chase a different failure. **You decide here what the contribution is, based on what you heard.**

**At the end:** a ranked list of failures and a written decision about which one you fix.

---

## Stage 4 — Understand what the vision model actually sees

Design a prompt that asks a vision-language model (VLM) to output structured JSON about each image: scene type, objects, state cues like "is the train moving," "is the person's mouth open," "are the doors open." Score the answers by hand. Break it on hard images: night, crowds, cases where motion is ambiguous. Try a second VLM.

**Why:** your planner is about to depend on what the VLM reports. If it says "train" but cannot tell whether the train is moving, your planner can never distinguish a sounding train from a silent one. You need to know which cues it reads reliably.

**At the end:** a list of state cues the VLM can be trusted on.

---

## Stage 5 — The oracle test: does planning help at all?

Write the JSON schema for your acoustic plans. Then hand-write perfect plans for all 30 probe images. Build the layered renderer that takes a plan, generates each layer separately, and mixes them with gains, onsets, fades and a shared reverb. Render each perfect plan two ways: as one combined prompt, and as separate layers. Blind-listen against B1 and MMAudio.

**This is the biggest decision point.** If perfect plans beat the baselines, planning is worth automating. If perfect plans sound no better, no planner you can build will do better either, and the project pivots. Lead with the benchmark and the failure taxonomy instead.

**At the end:** you know whether planning helps and which rendering helps more.

---

## Stage 6 — Build an automatic planner

Assuming stage 5 says planning helps: build two versions. First a rule-based planner (a hand-written table from objects to candidate sounds, with state cues adjusting probabilities), then an LLM planner (an LLM reads the perception JSON and outputs the plan, with evidence required for every layer). Compare both against your oracle plans. When something fails, swap in the oracle perception, then the oracle plan, to find out which stage caused the error.

**At the end:** you know where each planner goes wrong and whether rule-based or LLM is the right default.

---

## Stage 7 — Tune the rendering

Now that the pipeline works end to end, work on the parts that make it sound realistic. Compare "bed from full prompt + event layers over it" vs full layering. Tune gain rules and the shared reverb. Add a verify loop: the tagger checks that each planned event can be heard in its layer, and if not, regenerate up to a few times. Blind A/B listen between the two of you. Stop when two rounds of changes produce no audible gain.

**At the end:** the system sounds as good as you can make it with the current design.

---

## Stage 8 — Scale up, evaluate, write

Only now you touch the full benchmark. Do a fresh literature search in case anyone has published something that changes your claim. Build the 300-image benchmark with two-pass annotation and inter-annotator agreement. Run all systems on the benchmark, VGGSound subset and ImageHear. Run ablations. Run the human study: 2AFC (which image does this audio belong to), pairwise (which clip fits the image better), MOS (rate realism). Write a 4–6 page paper and release the code and benchmark.

**At the end:** a paper, a benchmark, and a system that other people can run.

---

## Two rules that run through all of it

**Break it before you tune it.** At every stage, after you build something, feed it the inputs most likely to make it fail. Silent traps, cluttered scenes, odd places. You learn more from one broken output than from ten that work.

**When something goes wrong, isolate which stage is to blame.** Swap in a hand-made correct version at one stage at a time:

- If swapping in a hand-written perception JSON fixes it, the problem is in perception.
- If swapping in a hand-written plan fixes it, the problem is in planning.
- If regenerating with a different seed fixes it, the problem is in rendering.

Use this every time. It tells you what to work on next instead of tuning everything at once.

---

The tracker sheet has every step as a row. Set each to "In progress" when you start it, log what you did in the lab notebook tab, and only mark "Done" when its "Done when" test is actually met.
