# Why the depth-one run stopped at 28 lines

Seed 620075 was the sole top-out in the [depth study](depth.csv). The controller lost its view of a moving piece when it touched the stack. All three final pieces locked by gravity. Only the first had an intended landing.

| Tick at 30 Hz | Observation and action |
| --- | --- |
| 547 | Piece 100 locked. The stack was 16 rows high with 28 lines cleared. |
| 548–551 | The planner aimed a vertical I at column 10. The controller rotated clockwise, moved right, released, then moved right again. |
| 552 | The I was in column 8, directly over an O. The [RGB reader](../../../tetris_ai/landing_policy.py) rejected the grounded pose. |
| 565 | The I locked in column 8. Its resulting board differed from the planned board. |
| 624 and 653 | The Z and L locked without new plans. The next spawn failed. |

Ticks and columns start at one. The controller issued no keys during the final 102 ticks. In a diagnostic copy of frame 552, removing only the supporting O cell made the reader recognize the vertical I again. The controller saw the original frame throughout the replay.

The three failed occupancy checks comprise **one mismatch and two missing plans**. Reporting three misplaced hard drops would misdiagnose the failure. This example motivates a separate test of contact-aware tracking on high stacks. A single failure cannot establish how often this mechanism occurs across other policies.

The [regression test](../../../tests/test_sprint_failure.py) clears the evaluation target after every lock and checks the complete board trajectory against the published digest. Run it from the project root with `python -m pytest -q tests/test_sprint_failure.py`.
