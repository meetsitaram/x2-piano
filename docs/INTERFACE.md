# Interface: what goes in, what the real robot needs

This repository stops at joint targets. Sending them to the real actuators is up to you.

## Action

50 rows a second, 34 numbers per row: the **angle each motor should go to**, in radians. This order everywhere (`x2_piano.robot.JOINTS`):

| Columns | Part | Joints, in order |
|---|---|---|
| 0-6 | right arm | shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist yaw, wrist pitch, wrist roll |
| 7-16 | right hand | thumb roll, thumb sideways (abad), thumb bend (mcp), index sideways, index bend (pip), middle bend, ring sideways, ring bend, little finger sideways, little finger bend |
| 17-23 | left arm | as the right arm |
| 24-33 | left hand | as the right hand |
| 34-36 | waist, only with `waist=True` | yaw, pitch, roll |

`env.step()` takes the same numbers scaled to [-1, 1] over each motor's range; `env.to_action(radians)` converts.
Left and right are mirror images: roll and yaw joints of the arms, and most thumb and sideways joints of the hands, have opposite signs.

Each hand has 6 more joints that nobody drives. They follow by a linkage (measured on the real hand), so do not command them.

## Arms on the real robot

- **How we do it:** our whole-body controller has an arm override. It takes 7 right and 7 left target angles in radians, 50 times a second, in the order
  above, and does the rest at 500 Hz. The hands get their targets on a separate channel.
- **Torque:** `kp * (target - angle) - kd * speed + weight of arm and hand`. The simulation does the same (`gravcomp`). Without the weight term the hands hang
  too low.

| Joint | kp (Nm/rad) | kd (Nm s/rad) | Largest torque (Nm) |
|---|---|---|---|
| shoulder pitch, roll | 139.6 | 3.11 | 36 |
| shoulder yaw | 49.5 | 1.10 | 24 |
| elbow | 148.4 | 3.54 | 24 |
| wrist yaw | 30.9 | 1.42 | 24 |
| wrist pitch, roll | 41.9 | 1.92 | 4.8 |

- **Speed:** our controller limits arm targets to 3 rad/s. `env` does too (`limit_speed=True`).
- **Smoothing:** we average the targets over 160 ms just before the motors. Without it the arms were visibly jerky. That alone adds 80 ms of delay.

## Hands on the real robot

- **The hand does not use this model's angles.** Convert first: `x2_piano.real_hand.to_robot(q[:, 7:17], "right")` gives degrees as the hand accepts and
  reports them, same joint order. It comes from measurements on one robot; check a few poses on yours.
- **Speed:** one finger alone ran clean at 180 deg/s, the thumb at 112. Several fingers fast at the same time caused load faults in early tests (clean at a peak
  of 45 deg/s each). When pressing a key a finger reached only about 70 deg/s, whatever was asked.
- **Opening** a finger is slower than closing: a spring does it. Lift the hand off a key with the arm.
- **Force:** about 5 N at a fingertip is the usual rating. Every millimetre asked for below the bottom of a key becomes force.

## Not in the simulation

| Real effect | Size we saw |
|---|---|
| Delay from command to motion | fingers 0.11 s, arms 0.15 to 0.26 s with smoothing |
| A balancing robot sways | a few mm to centimetres; here the body is perfectly still |
| Where the piano really stands | a few mm wrong each time it is set up; keys are 23 mm wide |

A policy for the real robot should be trained with random delays, a shifted piano and weaker, slower fingers.
