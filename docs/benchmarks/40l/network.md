# A compact landing evaluator for 40L

The [frozen export](network.json) contains a 481-parameter ReLU network and a seven-coefficient ordinary least squares (OLS) control. Both predict the same search teacher from the same six inputs and use the same training rows. This makes OLS the closest control for asking whether a nonlinear predictor helps. The [historical linear profile](../../../profiles/classic/landing.json) supplies a separate baseline and the teacher's immediate reward.

## Data and targets

The [trainer](../../../tetris_ai/sprint_net.py) uses the local Arena bag generator. It enumerates straight drops on an empty-start 20 × 10 board, updating the board after each chosen placement. The training generator accesses the queue directly. It evaluates neither screen recognition nor keyboard execution.

- Training uses seeds 610000–610095. On every eighth placement the third-ranked root is taken if available, otherwise the teacher's first choice is taken.
- Validation uses seeds 619000–619023, always following the teacher. Each trajectory ends on reaching 40 lines, exhausting valid paths or reaching 140 placements.
- Each root has its own three highest-scoring second moves. The third move maximizes the linear score after each retained move. Paths must be legal through all three placements. Roots without a full continuation receive no label.

For linear reward $r$ the target for each root is $r_1 + 0.75 \max (r_2 + 0.75 \max r_3)$. A positive affine transformation matches the mean and standard deviation of the historical linear scores over all **training** candidates. The model receives lines cleared, negative holes, negative total height, negative surface variation, negative maximum height and occupied bottom-row cells. It cannot distinguish identical feature vectors with different continuations.

The network has two hidden layers of 24 and 12 units. Adam minimizes squared error for 20 epochs on standardized inputs and targets using batches of 1,024, learning rate 0.003 and seed 618000. Training uses CPU float64. The final layer restores the calibrated score scale. OLS fits unstandardized inputs and a free intercept by least squares. The hybrid evaluator averages the historical score and network prediction equally.

## Validation

Training contains 238,631 candidates at 10,304 positions. Validation contains 57,186 candidates at 2,471 positions.

| Evaluator | Candidate RMSE | Best-move matches | Mean regret |
| --- | ---: | ---: | ---: |
| Historical linear | 9.377 | 1,914 | 1.780 |
| OLS | 8.482 | 1,883 | 1.944 |
| ReLU network | 8.198 | 1,879 | 1.896 |

RMSE weights each candidate equally. Best-move matches count positions where the predictor's first maximum attains the best teacher value within 1e-10 calibrated score units. Mean regret is the mean loss of teacher value from following that choice, weighted equally by position. Multiple roots can have the same value. Positions within a trajectory are correlated.

The network reduced candidate RMSE by 3.4% relative to OLS but matched the best move on four fewer positions. Many mediocre candidates contribute to squared error, whereas a controller acts only on its preferred move. The teacher also incorporates the historical evaluator directly. Use the independent 40L rollouts to judge completion and speed. These diagnostic metrics measure agreement with one teacher.

## Reproduce

Run from the repository root. The first command rebuilds labels and the OLS fit and checks the stored validation metrics. The second trains a separate copy under `runs/study/`.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m tetris_ai.sprint_net --verify --workers 6
python -m tetris_ai.sprint_net --workers 6 --output runs/study/network.json
python -m pytest -q tests/test_sprint_net.py
```

The reference used Windows x64, Python 3.12.10, NumPy 2.5.5 and PyTorch 2.9.1+cu128 on CPU. Different numerical libraries and matrix layouts can break near ties differently. Evaluation uses the shipped row-major arrays with NumPy and requires no PyTorch inference.
