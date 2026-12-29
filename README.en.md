# Stacking two blocks and carrying them together

[日本語](README.md) · English · [中文简介](README.md#中文简介)　|　[Replay with position data](https://fengmc2001.github.io/physical-ai/) · [Watch the 70.5 s demo](https://www.youtube.com/watch?v=hS34eNkm5VM) · [Four-page report in Japanese](delivery/説明資料_PAI最終課題_shigin123.pdf) · [Run data](examples/validated_multistep_run/)

The arm has to put the blue and yellow blocks on separate trays, push blue off its tray, stack yellow on top and carry both to the other tray. Moving the red block counts as a failure.

I gave Qwen3-VL one camera image and a single instruction that switched between Japanese, English and Chinese. A simulated Franka Panda arm executed the resulting plan in Genesis.

[![The arm sorts two blocks, stacks them and carries the pair to the second tray](docs/recorded-run.gif)](https://fengmc2001.github.io/physical-ai/)

*Recorded simulation at about 12× speed. [Full recording at normal speed](examples/validated_multistep_run/simulation.mp4).*

I built this on my own for the final assignment of [Physical AI 応用編1](https://weblab.t.u-tokyo.ac.jp/lecture/course-list/physical-ai/advanced1/) (2026 Summer), an open course offered by the Matsuo–Iwasawa Lab at the University of Tokyo’s School of Engineering. I completed the course in November 2026.

## What the model decides

Qwen3-VL-8B-Instruct picks the objects, the operations and their order. Here is the fourth step in [its plan](examples/validated_multistep_run/inference/plan.json).

```json
{"action": "stack", "object_id": "yellow_block", "support_id": "blue_block"}
```

A [validator](src/vla_trial/schema.py) checks the arguments and rejects unknown objects or any attempt to use the red block, even as a support. Before each move, the [controller](src/vla_trial/simulation.py) reads the current object positions from Genesis and solves for joint angles using inverse kinematics. I [extended the gripper fingers](src/vla_trial/finger_extensions.py) in the simulation so they could reach both blocks at once.

In a [separate trial](examples/additional_repeat_run/actions.json), the model issued the same pick-and-place command three times. The first move shifted the block by about 163 mm. Reusing the original coordinates would have sent the gripper to an empty spot.

## Did the stack stay together?

The last frame only shows where the blocks ended up. To check what happened in transit, I aligned 1,202 position samples with the recorded start and end of each action and applied the [predefined criteria](configs/tasks/multistep_stack_mixed.json).

| Measurement | One run with a fixed layout |
| --- | ---: |
| Criteria met across five actions | 7 of 7 |
| Distance the blue block was pushed | 175.989 mm |
| Largest horizontal offset between block centers in transit | 0.266 mm across 389 samples |
| Maximum displacement of the red block | Under 0.001 mm |

I used the model without fine-tuning. The controller has access to ground-truth simulator coordinates. I haven’t tested physical hardware or estimated success rates across layouts or languages. The [run log](examples/validated_multistep_run/trial-summary.json) records development failures separately.

## Check the recording locally

Use Python 3.11–3.13. The check runs on the CPU with the standard library and uses the saved data, so you can skip model weights and simulator setup.

```sh
git clone https://github.com/Fengmc2001/vla-trial-physical-ai-2026.git
cd vla-trial-physical-ai-2026
python3 scripts/verify_demo.py
```

The last line, `protected_object_moved (expected)`, is a negative control. The script shifts red by 30 mm for a single sample in a copy of the trajectory. The final frame stays the same, but the evaluator must reject the run. The original files are untouched.

[Scoring code](src/vla_trial/evaluation_multistep.py) · [Next experiment](docs/evaluation-plan.md) · [Full setup and GPU run](docs/TECHNICAL_REFERENCE.md) · [中文使用说明](docs/USER_GUIDE_ZH.md) · [Credits](THIRD_PARTY_NOTICES.md)
