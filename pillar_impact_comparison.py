#!/usr/bin/env python3
"""
PILLAR IMPACT COMPARISON: Test each pillar individually to isolate improvements.

This script reads the processed data (FEATURE_COLS, train/test splits)
and runs 4 separate backtests with different pillar combinations:

  Run 1: Baseline (XGB only, no pillar features, no weights)
  Run 2: +Pillar 1 (friction + weights)
  Run 3: +Pillar 1+2 (friction + weights + regime features)
  Run 4: +Pillar 1+2+3 (friction + weights + regime features + ensemble)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


def run_comparison_test(test_df, train_df, FEATURE_COLS, FEATURE_COLS_REGIME):
    """
    Run 4 separate test scenarios to isolate pillar impacts.
    """

    print("="*80)
    print("PILLAR IMPACT COMPARISON TEST")
    print("="*80)

    # Common config
    SEED = 42
    TC_ONE_WAY = 0.001
    TOP_N = 2
    WEEKS_PER_YEAR = 52

    def backtest_simple(df, pred_col="pred_prob"):
        """Quick backtest to extract Sharpe."""
        weekly_dates = sorted(df["date"].unique())
        port_returns = []
        prev_selected = set()

        for i in range(len(weekly_dates) - 1):
            dt = weekly_dates[i]
            week_df = df[df["date"] == dt].copy()
            week_df = week_df.sort_values(pred_col, ascending=False)
            selected = list(week_df.head(TOP_N)["ticker"])

            if len(selected) == 0:
                continue

            # Average return of selected stocks
            port_ret_gross = week_df[week_df["ticker"].isin(selected)]["next_ret"].mean()

            # TC proportional to changes
            n_change = len(set(selected) ^ prev_selected)
            tc_cost = (n_change * TC_ONE_WAY) / TOP_N

            port_ret_net = port_ret_gross - tc_cost
            port_returns.append(port_ret_net)

            prev_selected = set(selected)

        if len(port_returns) == 0:
            return np.nan

        returns = np.array(port_returns)
        annual_sharpe = (returns.mean() / returns.std()) * np.sqrt(WEEKS_PER_YEAR) if returns.std() > 0 else 0
        return annual_sharpe

    results = []

    # ────────────────────────────────────────────────────────────────────────
    # SCENARIO 1: BASELINE (XGB, standard target, no weights, only base features)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("SCENARIO 1: BASELINE")
    print("─"*80)
    print("  • Model: XGBoost only (no ensemble)")
    print("  • Target: Standard (return > 0, not friction-adjusted)")
    print("  • Weights: Uniform (no magnitude weighting)")
    print("  • Features: Base features only (no regime)")

    try:
        # Re-create standard target (no friction adjustment)
        train_baseline = train_df.copy()
        test_baseline = test_df.copy()

        # Standard binary target
        train_baseline["target_std"] = (train_baseline["next_ret"] > 0).astype(int)
        test_baseline["target_std"] = (test_baseline["next_ret"] > 0).astype(int)

        # Uniform weights
        train_baseline["weight_std"] = np.ones(len(train_baseline))
        test_baseline["weight_std"] = np.ones(len(test_baseline))

        # Use base features only
        feature_cols_base = [c for c in FEATURE_COLS if c not in
                             ["beta_60d", "market_regime", "regime_x_beta", "is_tech",
                              "is_defensive", "regime_defense_score"]]

        X_train_base = train_baseline[feature_cols_base].values
        y_train_base = train_baseline["target_std"].values
        X_test_base = test_baseline[feature_cols_base].values

        scaler_base = RobustScaler()
        X_train_base = scaler_base.fit_transform(X_train_base)
        X_test_base = scaler_base.transform(X_test_base)

        # Handle NaN
        col_med = np.nanmedian(X_train_base, axis=0)
        X_train_base = np.where(np.isnan(X_train_base), col_med, X_train_base)
        X_test_base = np.where(np.isnan(X_test_base), col_med, X_test_base)

        # Train XGBoost
        scale_pw = (y_train_base == 0).sum() / max((y_train_base == 1).sum(), 1)
        xgb_base = XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pw, random_state=SEED, use_label_encoder=False,
            eval_metric="auc", n_jobs=-1
        )
        xgb_base.fit(X_train_base, y_train_base, verbose=False)

        test_baseline["pred_prob"] = xgb_base.predict_proba(X_test_base)[:, 1]
        sharpe_s1 = backtest_simple(test_baseline)

        print(f"  ✓ Sharpe (net of TC): {sharpe_s1:.4f}")
        results.append(("BASELINE", sharpe_s1))

    except Exception as e:
        print(f"  ✗ Error: {e}")
        results.append(("BASELINE", np.nan))

    # ────────────────────────────────────────────────────────────────────────
    # SCENARIO 2: +PILLAR 1 (friction adjusted + sample_weight)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("SCENARIO 2: +PILLAR 1 (Friction-Adjusted Target + Sample Weights)")
    print("─"*80)
    print("  • Model: XGBoost only (no ensemble)")
    print("  • Target: Friction-adjusted (return > 0.2%)")
    print("  • Weights: Magnitude-based (|return| in bps)")
    print("  • Features: Base features only (no regime)")

    try:
        train_p1 = train_df.copy()
        test_p1 = test_df.copy()

        # Friction-adjusted target
        train_p1["target_p1"] = (train_p1["next_ret"] > 0.002).astype(int)
        test_p1["target_p1"] = (test_p1["next_ret"] > 0.002).astype(int)

        # Sample weights
        train_p1["weight_p1"] = np.abs(train_p1["next_ret"]) * 10000
        train_p1["weight_p1"] = train_p1["weight_p1"].clip(lower=0.1)

        # Base features only
        X_train_p1 = train_p1[feature_cols_base].values
        y_train_p1 = train_p1["target_p1"].values
        w_train_p1 = train_p1["weight_p1"].values
        X_test_p1 = test_p1[feature_cols_base].values

        scaler_p1 = RobustScaler()
        X_train_p1 = scaler_p1.fit_transform(X_train_p1)
        X_test_p1 = scaler_p1.transform(X_test_p1)

        # Handle NaN
        col_med = np.nanmedian(X_train_p1, axis=0)
        X_train_p1 = np.where(np.isnan(X_train_p1), col_med, X_train_p1)
        X_test_p1 = np.where(np.isnan(X_test_p1), col_med, X_test_p1)

        # Train with weights
        scale_pw = (y_train_p1 == 0).sum() / max((y_train_p1 == 1).sum(), 1)
        xgb_p1 = XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pw, random_state=SEED, use_label_encoder=False,
            eval_metric="auc", n_jobs=-1
        )
        xgb_p1.fit(X_train_p1, y_train_p1, sample_weight=w_train_p1, verbose=False)

        test_p1["pred_prob"] = xgb_p1.predict_proba(X_test_p1)[:, 1]
        sharpe_s2 = backtest_simple(test_p1)

        print(f"  ✓ Sharpe (net of TC): {sharpe_s2:.4f}")
        print(f"  ∆ vs Baseline: {sharpe_s2 - results[0][1]:+.4f} ({((sharpe_s2-results[0][1])/results[0][1]*100):+.1f}%)")
        results.append(("PILLAR 1", sharpe_s2))

    except Exception as e:
        print(f"  ✗ Error: {e}")
        results.append(("PILLAR 1", np.nan))

    # ────────────────────────────────────────────────────────────────────────
    # SCENARIO 3: +PILLAR 1+2 (+ regime features)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("SCENARIO 3: +PILLAR 1+2 (Friction + Weights + Regime Features)")
    print("─"*80)
    print("  • Model: XGBoost only (no ensemble)")
    print("  • Target: Friction-adjusted (return > 0.2%)")
    print("  • Weights: Magnitude-based (|return| in bps)")
    print("  • Features: Base + regime (beta_60d, market_regime, etc)")

    try:
        train_p12 = train_df.copy()
        test_p12 = test_df.copy()

        train_p12["target_p12"] = (train_p12["next_ret"] > 0.002).astype(int)
        test_p12["target_p12"] = (test_p12["next_ret"] > 0.002).astype(int)

        train_p12["weight_p12"] = np.abs(train_p12["next_ret"]) * 10000
        train_p12["weight_p12"] = train_p12["weight_p12"].clip(lower=0.1)

        # Use ALL features including regime
        X_train_p12 = train_p12[FEATURE_COLS].values
        y_train_p12 = train_p12["target_p12"].values
        w_train_p12 = train_p12["weight_p12"].values
        X_test_p12 = test_p12[FEATURE_COLS].values

        scaler_p12 = RobustScaler()
        X_train_p12 = scaler_p12.fit_transform(X_train_p12)
        X_test_p12 = scaler_p12.transform(X_test_p12)

        col_med = np.nanmedian(X_train_p12, axis=0)
        X_train_p12 = np.where(np.isnan(X_train_p12), col_med, X_train_p12)
        X_test_p12 = np.where(np.isnan(X_test_p12), col_med, X_test_p12)

        scale_pw = (y_train_p12 == 0).sum() / max((y_train_p12 == 1).sum(), 1)
        xgb_p12 = XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            scale_pos_weight=scale_pw, random_state=SEED, use_label_encoder=False,
            eval_metric="auc", n_jobs=-1
        )
        xgb_p12.fit(X_train_p12, y_train_p12, sample_weight=w_train_p12, verbose=False)

        test_p12["pred_prob"] = xgb_p12.predict_proba(X_test_p12)[:, 1]
        sharpe_s3 = backtest_simple(test_p12)

        print(f"  ✓ Sharpe (net of TC): {sharpe_s3:.4f}")
        print(f"  ∆ vs Baseline: {sharpe_s3 - results[0][1]:+.4f}")
        print(f"  ∆ vs P1 only: {sharpe_s3 - results[1][1]:+.4f}")
        results.append(("PILLAR 1+2", sharpe_s3))

    except Exception as e:
        print(f"  ✗ Error: {e}")
        results.append(("PILLAR 1+2", np.nan))

    # ────────────────────────────────────────────────────────────────────────
    # SCENARIO 4: +PILLAR 1+2+3 (+ ensemble)
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "─"*80)
    print("SCENARIO 4: +PILLAR 1+2+3 (Friction + Weights + Regime + Ensemble)")
    print("─"*80)
    print("  • Model: Ensemble (LR + RF + XGB)")
    print("  • Target: Friction-adjusted (return > 0.2%)")
    print("  • Weights: Magnitude-based (|return| in bps)")
    print("  • Features: Base + regime")

    try:
        train_p123 = train_df.copy()
        test_p123 = test_df.copy()

        train_p123["target_p123"] = (train_p123["next_ret"] > 0.002).astype(int)
        test_p123["target_p123"] = (test_p123["next_ret"] > 0.002).astype(int)

        train_p123["weight_p123"] = np.abs(train_p123["next_ret"]) * 10000
        train_p123["weight_p123"] = train_p123["weight_p123"].clip(lower=0.1)

        X_train_p123 = train_p123[FEATURE_COLS].values
        y_train_p123 = train_p123["target_p123"].values
        w_train_p123 = train_p123["weight_p123"].values
        X_test_p123 = test_p123[FEATURE_COLS].values

        scaler_p123 = RobustScaler()
        X_train_p123 = scaler_p123.fit_transform(X_train_p123)
        X_test_p123 = scaler_p123.transform(X_test_p123)

        col_med = np.nanmedian(X_train_p123, axis=0)
        X_train_p123 = np.where(np.isnan(X_train_p123), col_med, X_train_p123)
        X_test_p123 = np.where(np.isnan(X_test_p123), col_med, X_test_p123)

        # Train ensemble
        scale_pw = (y_train_p123 == 0).sum() / max((y_train_p123 == 1).sum(), 1)

        lr = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000,
                                class_weight='balanced', random_state=SEED)
        rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=SEED, n_jobs=-1)
        xgb = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05,
                           scale_pos_weight=scale_pw, random_state=SEED, use_label_encoder=False,
                           eval_metric="auc", n_jobs=-1)

        lr.fit(X_train_p123, y_train_p123, sample_weight=w_train_p123)
        rf.fit(X_train_p123, y_train_p123, sample_weight=w_train_p123)
        xgb.fit(X_train_p123, y_train_p123, sample_weight=w_train_p123, verbose=False)

        # Ensemble predictions
        lr_pred = lr.predict_proba(X_test_p123)[:, 1]
        rf_pred = rf.predict_proba(X_test_p123)[:, 1]
        xgb_pred = xgb.predict_proba(X_test_p123)[:, 1]
        ensemble_pred = (lr_pred + rf_pred + xgb_pred) / 3

        test_p123["pred_prob"] = ensemble_pred
        sharpe_s4 = backtest_simple(test_p123)

        print(f"  ✓ Sharpe (net of TC): {sharpe_s4:.4f}")
        print(f"  ∆ vs Baseline: {sharpe_s4 - results[0][1]:+.4f}")
        print(f"  ∆ vs P1+2: {sharpe_s4 - results[2][1]:+.4f}")
        results.append(("PILLAR 1+2+3", sharpe_s4))

    except Exception as e:
        print(f"  ✗ Error: {e}")
        results.append(("PILLAR 1+2+3", np.nan))

    # ────────────────────────────────────────────────────────────────────────
    # SUMMARY TABLE
    # ────────────────────────────────────────────────────────────────────────
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)

    results_df = pd.DataFrame([
        {"Scenario": r[0], "Sharpe": r[1], "∆ vs Baseline": r[1] - results[0][1]
                                           if not np.isnan(r[1]) and not np.isnan(results[0][1]) else np.nan}
        for r in results
    ])
    print("\n" + results_df.to_string(index=False))

    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80)

    # Identify which pillar helps most
    valid_results = [(name, val) for name, val in results if not np.isnan(val)]
    if len(valid_results) > 1:
        best_idx = np.argmax([v for _, v in valid_results])
        best_scenario = valid_results[best_idx]
        print(f"\n✓ Best performing: {best_scenario[0]} (Sharpe {best_scenario[1]:.4f})")

        p1_gain = results[1][1] - results[0][1] if not np.isnan(results[1][1]) else 0
        p2_gain = results[2][1] - results[1][1] if len(results) > 2 and not np.isnan(results[2][1]) and not np.isnan(results[1][1]) else 0
        p3_gain = results[3][1] - results[2][1] if len(results) > 3 and not np.isnan(results[3][1]) and not np.isnan(results[2][1]) else 0

        print(f"\n  Pillar 1 contribution: {p1_gain:+.4f}")
        print(f"  Pillar 2 contribution: {p2_gain:+.4f}")
        print(f"  Pillar 3 contribution: {p3_gain:+.4f}")

if __name__ == "__main__":
    print("\nNote: This script needs access to processed data from code.ipynb")
    print("Please run code.ipynb first, then load and call run_comparison_test()")
    print("\nExample usage in notebook:")
    print("  exec(open('pillar_impact_comparison.py').read())")
    print("  run_comparison_test(test_df, train_df, FEATURE_COLS, FEATURE_COLS_REGIME)")
