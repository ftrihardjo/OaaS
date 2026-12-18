"""Phase 0 end-to-end engine example: scenarios -> options -> cash ledger -> master -> actions.

Run:  uv run python scripts/engine_example.py
Pure engine only -- no database, Redis, Docker or network. Doubles as a developer smoke test.
"""

import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.append(str(backend_dir))

import numpy as np  # noqa: E402

from src.engine.ledger import baseline_receipts, build_ledger  # noqa: E402
from src.engine.milp.runner import run_solve  # noqa: E402
from src.engine.options import generate_options  # noqa: E402
from src.engine.synth import three_sku_two_supplier  # noqa: E402

WEEKS = 4


def main() -> None:
    m = three_sku_two_supplier()
    assert m.cash is not None
    scn = m.make_scenarios(n_scenarios=64, seed=7)
    opts = generate_options(
        scn,
        m.economics,
        m.supply,
        m.suppliers,
        weeks=WEEKS,
        shelf=m.shelf,
        lots=m.lots,
        review_days=m.review_days,
    )
    receipts = baseline_receipts(scn, m.economics, weeks=WEEKS)
    led = build_ledger(m.cash, receipts, scn.weights, kappa=0.2)
    plan = run_solve(opts, m.suppliers, led, scn.weights, scenario_seed=7)

    print(f"status={plan.status.value}  objective={plan.objective}  gap={plan.gap}")
    print(f"solver_seconds={plan.solver_seconds:.3f}  model_version={plan.model_version}")
    print(f"input_hash={plan.input_hash}")
    print(f"scenario_fingerprint={scn.fingerprint()}")
    if plan.status.value not in ("optimal", "feasible"):
        print("diagnostics:", plan.diagnostics)
        return

    lam = plan.cash_duals
    big = plan.payment_prices
    assert lam is not None and big is not None
    print(f"\nprice of cash  lambda_t={np.round(lam, 4)}  Lambda_tau={np.round(big, 4)}")
    print(f"cumulative cash capacity CC_t={np.round(led.capacity, 2)}\n")

    header = f"{'SKU':<5}{'action':<22}{'margin':>10}{'service':>9}{'waste':>8}  cash-by-week"
    print(header)
    print("-" * len(header))
    for k in sorted(plan.chosen):
        o = plan.chosen[k]
        null = opts[k].options[0]  # null option is first: the do-nothing baseline
        if o.is_null:
            action = "do nothing"
        else:
            action = f"buy {o.qty} from {o.supplier} (tier {o.tier})"
        cash = ", ".join(f"{x:.0f}" for x in o.cash)
        print(f"{k:<5}{action:<22}{o.value:>10.2f}{o.service_level:>9.3f}{o.expected_waste:>8.2f}  [{cash}]")
        uplift = o.value - null.value
        lift = o.service_level - null.service_level
        print(f"     vs do-nothing: margin +{uplift:.2f}, service +{lift:.3f}")


if __name__ == "__main__":
    main()
