# Update the Pose, Keep the Hand

**Updating a 3D hand tracker without breaking the robot hand it drives.**
Research project, work in progress (December 2026).

Two-page summary: [English PDF](docs/summary_en.pdf) · [한국어 PDF](docs/summary_ko.pdf)

![Summary, page 1](docs/summary_en_page1.png)

## The problem

A hand tracker (HaMeR, WiLoR) turns one camera photo into a 3D hand: 16 joint rotations (the finger pose) and
10 shape numbers (the hand's size and proportions). A robot hand (Allegro, LEAP, Shadow) then follows that hand.

When such a tracker is fine-tuned on new data, its usual accuracy score improves and the robot's finger commands
get worse. The update also learns the hand sizes of its new training people, and then draws everybody's hand
smaller. The usual score (PA-MPJPE) re-sizes every hand before it measures, so it cannot see this. A robot whose
fingers follow the fingertip positions can.

## The idea

Take the **finger pose from the updated tracker** and keep the **hand size from the original tracker**, or
measure the size once for the person who drives the robot.

- **At use time**, with no extra training: `hand = MANO(pose of the update, shape of the original)`.
- **In training** (a second form, being tested now): the position loss compares the same hand in two poses,
  `| MANO(trained pose, original shape) - MANO(labelled pose, original shape) |`, so only a better pose can
  lower it. Changing the hand's size cannot.

## Results so far: development, not a final test

HaMeR tracker, 4 HO-Cap people it never trained on, 10,000 frames, mean of two training repeats. The robot error
is the gap between the robot's finger joint commands and the commands the true hand gives (fingertip mode, mean
over the three robot hands).

| Version | Usual score, re-sized (mm) | Hand error, not re-sized (mm) | Robot command error (°) |
|---|---|---|---|
| Original tracker | 6.58 | 9.25 | 6.34 |
| Routine update | 5.68 | 10.47 | 7.71 |
| Update with the original's hand size (ours) | 5.66 | 8.48 | 5.70 |

Across the 13 people the tracker never trained on (HO-Cap and ARCTIC), the robot commands moved closer to the
true hand's for 3 people with the routine update, for 12 with the size kept, and for 13 with the size measured
once. Page 2 of the summary shows this per group.

![Summary, page 2](docs/summary_en_page2.png)

**Limits**

- These are development results, on people that earlier tests had already looked at. The final test (9 people,
  18,000 frames, OakInk2) is prepared and has not run. Its rules and predictions are written before any tracker
  runs on it.
- The gain comes from the kept size, not from how the update is trained: two differently trained updates give
  5.73° and 5.70° once the size is kept.
- On a second tracker (WiLoR), keeping the size removes the harm and adds no gain (5.57° to 5.63°; routine
  update 7.70°).
- On people a tracker already knew, every update is worse than the original.
- "Measured once" uses each person's labelled hand size, which is the best a real one-time measurement could do.

**How the project tests.** Predictions are written down before each test. So far 62 were scored and 50 came
true; the misses are reported as misses.

## Run the code sample

```
python same_hand_update.py            # the demo table
python same_hand_update.py --check    # the self-checks
```

It needs Python and numpy, nothing else (tested with Python 3.11 and 3.12, numpy 1.26 and 2.4). [`same_hand_update.py`](same_hand_update.py) holds the method's
arithmetic, the three measures, two small stand-ins for the two ways of turning a hand into robot commands, a
synthetic demo and self-checks. It uses a toy hand in place of the MANO hand model, whose licence does not allow
it to be shipped here. The demo's numbers illustrate the mechanism; they are not project results.

```
SYNTHETIC DEMO (toy hand, toy robot finger): an illustration of the mechanism, not project results

tracker version               usual score  no re-sizing    hand size     robot error       robot error
                                 (PA, mm)          (mm)  (over true)  fingertip mode  joint-angle mode
original tracker                     5.40          7.78        1.007           6.91°             3.96°
routine update                       4.73          9.60        0.932           9.15°             3.43°
pose-only update (ours)              4.73          7.21        1.007           6.71°             3.43°
ours + size measured once            4.63          4.55        1.000           2.69°             3.43°

Against the original tracker (errors: lower is better):
  usual score         routine update 12 % lower: the score re-sizes each hand, so it cannot see the shrink
  robot, fingertip    routine update 32 % higher;  pose-only update 3 % lower;  with the size measured once 61 % lower
  robot, joint-angle  all three updated versions 13 % lower: this mode never sees hand size
```

## What is in this repository

| Path | What it is |
|---|---|
| [`same_hand_update.py`](same_hand_update.py) | Runnable code sample of the method (numpy only) |
| [`docs/`](docs) | The two-page summary in English and Korean, as PDF and as page pictures |
| [`research_code/method/`](research_code/method) | Project scripts of the method: the training arithmetic, the at-use form and its measures, the HaMeR training script, the robot-error reading |
| [`research_code/final_test_preparation/`](research_code/final_test_preparation) | Project scripts that prepared the final test group: recording draw, checked download, crops and labels, a rendering check for hidden hands, hand-object touch marks |

The scripts in `research_code` are reading copies. They import other project modules and read data that are not
in this repository, so they do not run alone. See [`research_code/README.md`](research_code/README.md).

## What is not here, and why

- **Datasets and photos**, apart from the few pictures in the summary: their licences do not allow it (for
  example DexYCB is CC BY-NC and HO-3D is research-only), or they are simply large.
- **Model weights and the MANO hand model.** MANO has its own research licence. WiLoR is CC BY-NC-ND, so
  nothing derived from its weights leaves the project's server.
- **The full experiment code, its records and the paper draft.** The work is unpublished.

## Credits

- The repository owner runs the project: the research questions, the decisions and the approval of every test.
- The code and the analysis were written with **Claude Code** (Anthropic's AI coding assistant), which is
  credited as co-author of every commit in this repository.
- Trackers: HaMeR and WiLoR. Hand model: MANO. Robot commands: dex-retargeting. Robot models: dex-urdf (Allegro,
  LEAP, Shadow). Simulation and drawing: MuJoCo, pyrender.
- Data: HOGraspNet (update data), HO-Cap, ARCTIC, DexYCB, OakInk2 (tests).
- Pictures in `docs/`: one HO-Cap photo (CC BY 4.0) and nine cropped OakInk2 photos (CC BY-SA 4.0).

No licence has been chosen for this repository yet. Please ask before you reuse the code.

## 한국어 요약

3D 손 추적 모델(HaMeR, WiLoR)을 새 데이터로 미세조정하면 기존 정확도 지표(PA-MPJPE)는 좋아지지만, 그 손을
따라 움직이는 로봇 손의 명령은 오히려 나빠집니다. 업데이트가 새 학습 데이터 사람들의 작은 손 크기까지
배워서 모든 손을 작게 만들기 때문입니다. 기존 지표는 오차를 재기 전에 손 크기를 정답에 맞추므로 이 변화를
보지 못합니다.

이 프로젝트의 제안은 **손가락 자세는 업데이트된 모델에서 가져오고, 손 크기는 원본 모델의 것을 유지**하는
것입니다. 개발 단계 결과(HO-Cap 4명, 10,000 프레임)에서 로봇 손가락 명령 오차는 원본 6.34°, 일반 업데이트
7.71°, 제안 방법 5.70°였습니다. 아직 최종 테스트 결과가 아니며, 9명(18,000 프레임)의 최종 테스트는 준비만
마친 상태입니다. 자세한 내용은 [한국어 요약 PDF](docs/summary_ko.pdf)를 참고해 주세요.
