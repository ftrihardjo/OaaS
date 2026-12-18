"""Small authenticated browser view for reviewing a persisted replenishment plan."""

# The self-contained document intentionally keeps CSS and browser templates in
# readable lines; Python's line-length rule is not useful for this payload.
# ruff: noqa: E501

from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape
from typing import Any


def _action_payload(action: Any) -> dict[str, Any]:
    quantity = action.edited_qty if action.edited_qty is not None else action.qty
    unit_cost = float(action.spend) / action.qty if action.qty else 0.0
    return {
        "id": action.id,
        "sku_code": action.sku_code,
        "location_code": action.location_code,
        "kind": action.kind,
        "qty": action.qty,
        "edited_qty": action.edited_qty,
        "supplier_code": action.supplier_code,
        "tier": action.tier,
        "spend": unit_cost * quantity,
        "solver_spend": action.spend,
        "service_level": action.service_level,
        "expected_waste": action.expected_waste,
        "gate_state": action.gate_state,
        "review_state": action.review_state,
        "rejection_reason": action.rejection_reason,
        "explanation": action.explanation or {},
    }


def render_review_page(plan_run: Any, actions: Sequence[Any], tenant_id: Any) -> str:
    """Render a self-contained review page; action values are escaped in the browser."""
    payload = {
        "planRunId": plan_run.id,
        "tenantId": str(tenant_id),
        "status": plan_run.status,
        "asOf": plan_run.as_of.isoformat(),
        "modelVersion": plan_run.model_version,
        "baselineNote": plan_run.baseline_note,
        "actions": [_action_payload(action) for action in actions],
    }
    # JSON is placed in a raw-text script element. Escape '<' so untrusted text
    # cannot terminate the element and become executable markup.
    serialized = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    title = escape(f"OaaS replenishment review · plan {plan_run.id}")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{ color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; background: #f5f7fb; color: #182230; }}
    body {{ margin: 0; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 32px 20px 64px; }}
    header {{ display: flex; justify-content: space-between; gap: 24px; align-items: end; margin-bottom: 24px; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .muted {{ color: #667085; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .metric, .card {{ background: white; border: 1px solid #e4e7ec; border-radius: 12px; box-shadow: 0 2px 8px #1018280a; }}
    .metric {{ padding: 16px; }}
    .metric strong {{ display: block; font-size: 20px; margin-top: 5px; }}
    .card {{ padding: 20px; margin: 12px 0; }}
    .card-head {{ display: flex; justify-content: space-between; gap: 16px; align-items: start; }}
    .card h2 {{ margin: 0; font-size: 18px; }}
    .pill {{ display: inline-block; border-radius: 99px; padding: 4px 9px; font-size: 12px; font-weight: 700; background: #eef2ff; color: #3730a3; }}
    .pill.blocked, .pill.rejected {{ background: #fff1f3; color: #b42318; }}
    .pill.approved, .pill.edited {{ background: #ecfdf3; color: #027a48; }}
    .facts {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 18px 0; }}
    .fact label {{ display: block; color: #667085; font-size: 12px; margin-bottom: 4px; }}
    .fact strong {{ font-size: 15px; }}
    .reason {{ background: #f8f9fc; border-left: 3px solid #6172f3; padding: 12px 14px; line-height: 1.5; }}
    .actions {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }}
    button {{ border: 0; border-radius: 8px; padding: 9px 13px; cursor: pointer; font-weight: 700; background: #4f46e5; color: white; }}
    button.secondary {{ background: #eef2f6; color: #344054; }}
    button.danger {{ background: #b42318; }}
    button:disabled {{ opacity: .55; cursor: wait; }}
    .empty {{ padding: 28px; text-align: center; background: white; border: 1px dashed #98a2b3; border-radius: 12px; }}
    #notice {{ min-height: 24px; color: #027a48; font-weight: 600; }}
    @media (max-width: 760px) {{ .summary, .facts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} header {{ display: block; }} }}
  </style>
</head>
<body>
<main>
  <header>
    <div><div class="muted">Weekly replenishment review</div><h1>Plan <span id="plan-id"></span></h1><div class="muted" id="plan-meta"></div></div>
    <a id="export-link" href="#">Download approved CSV</a>
  </header>
  <section class="summary" id="summary"></section>
  <div id="notice" role="status"></div>
  <section id="actions"></section>
</main>
<script type="application/json" id="payload">{serialized}</script>
<script>
(() => {{
  const data = JSON.parse(document.getElementById('payload').textContent);
  const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, (c) => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
  const money = (value) => Number(value || 0).toLocaleString(undefined, {{ style: 'currency', currency: 'USD' }});
  const pct = (value) => `${{(Number(value || 0) * 100).toFixed(1)}}%`;
  document.getElementById('plan-id').textContent = `#${{data.planRunId}}`;
  document.getElementById('plan-meta').textContent = `As of ${{data.asOf}} · ${{data.status}} · model ${{data.modelVersion}}`;
  document.getElementById('export-link').href = `/api/v1/plans/${{data.planRunId}}/export.csv`;
  const counts = data.actions.reduce((acc, action) => {{ acc[action.review_state] = (acc[action.review_state] || 0) + 1; return acc; }}, {{}});
  document.getElementById('summary').innerHTML = ['proposed','approved','edited','rejected'].map((state) => `<div class="metric"><span class="muted">${{esc(state)}}</span><strong>${{counts[state] || 0}}</strong></div>`).join('');
  const notice = document.getElementById('notice');
  const actions = document.getElementById('actions');
  const render = () => {{
    if (!data.actions.length) {{ actions.innerHTML = '<div class="empty">No actions were persisted for this plan.</div>'; return; }}
    actions.innerHTML = data.actions.map((a) => {{
      const e = a.explanation || {{}};
      const stateClass = ['approved','edited','rejected'].includes(a.review_state) ? a.review_state : (a.gate_state !== 'ready' ? 'blocked' : '');
      const editable = a.gate_state === 'ready';
      return `<article class="card"><div class="card-head"><div><h2>${{esc(a.sku_code)}} · ${{esc(a.location_code)}}</h2><div class="muted">${{esc(e.action || a.kind)}} · supplier ${{esc(a.supplier_code)}}</div></div><span class="pill ${{stateClass}}">${{esc(a.review_state)}}${{a.gate_state !== 'ready' ? ` · ${{esc(a.gate_state)}}` : ''}}</span></div>
      <div class="facts"><div class="fact"><label>Recommended quantity</label><strong>${{esc(a.edited_qty ?? a.qty)}} units</strong></div><div class="fact"><label>Spend</label><strong>${{money(a.spend)}}</strong></div><div class="fact"><label>Service level</label><strong>${{pct(a.service_level)}}</strong></div><div class="fact"><label>Expected waste</label><strong>${{Number(a.expected_waste || 0).toFixed(1)}} units</strong></div></div>
      <div class="reason"><strong>Why this recommendation</strong><br>${{esc(e.reason || 'No explanation was recorded.')}}<br><span class="muted">Margin vs no order: ${{money(e.margin_vs_no_order)}} · Service vs no order: ${{pct(e.service_vs_no_order)}} · Reduced cost: ${{e.reduced_cost == null ? 'not available' : money(e.reduced_cost)}}</span></div>
      <div class="actions">${{editable ? `<button data-action="approve" data-id="${{a.id}}">Approve</button><button class="secondary" data-action="edit" data-id="${{a.id}}">Edit quantity</button>` : ''}}<button class="danger" data-action="reject" data-id="${{a.id}}">Reject</button></div></article>`;
    }}).join('');
  }};
  const refreshAction = async (id, action) => {{
    const item = data.actions.find((candidate) => candidate.id === id);
    if (!item) return;
    let body = {{}};
    if (action === 'edit') {{ const value = window.prompt('Approved quantity', String(item.edited_qty ?? item.qty)); if (value === null) return; body = {{ qty: Number(value) }}; }}
    if (action === 'reject') {{ const value = window.prompt('Reason for rejection'); if (!value) return; body = {{ reason: value }}; }}
    const endpoint = action === 'approve' ? 'approve' : action;
    const response = await fetch(`/api/v1/plans/${{data.planRunId}}/actions/${{id}}/${{endpoint}}`, {{ method: 'POST', headers: {{ 'Content-Type': 'application/json', 'X-Tenant-Id': data.tenantId }}, body: JSON.stringify(body) }});
    if (!response.ok) {{ notice.textContent = `Could not ${{action}} this action (${{response.status}}).`; notice.style.color = '#b42318'; return; }}
    const updated = await response.json();
    Object.assign(item, updated); notice.textContent = `Action ${{action}}d for ${{item.sku_code}}.`; notice.style.color = '#027a48'; render();
  }};
  actions.addEventListener('click', (event) => {{ const button = event.target.closest('button[data-action]'); if (button) refreshAction(Number(button.dataset.id), button.dataset.action); }});
  render();
}})();
</script>
</body>
</html>"""
