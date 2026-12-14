import numpy as np
import pandas as pd


budget = 140
target_cpa = 10
minutes = 24 * 60

seeds = {
    'train': range(1000, 1060),
    'validation': range(2000, 2030),
    'test': range(3000, 3100),
}


def make_day(seed, delays):
    rng = np.random.default_rng(seed)
    cvr = np.array([0.045, 0.105]) * rng.uniform(0.7, 1.3, 2)
    segment = rng.integers(2, size=minutes)
    price = 1.6 * np.cbrt(rng.random(minutes))
    purchase = rng.random(minutes) < cvr[segment]
    lag = rng.choice(delays.index, size=minutes, p=delays.values)

    return pd.DataFrame({
        'segment': segment, 'price': price, 'purchase': purchase,
        'lag': lag, 'true_cvr': cvr[segment]
    })


def simulate(day, method, window, prior, weight):
    wait = {'Naive': 1, 'Mature': max(1, window)}[method]
    shows = np.full(2, weight, dtype=float)
    buys = np.array(prior) * weight
    pending = [[] for _ in range(len(day))]
    estimates = np.empty((len(day), 2))
    won = np.zeros(len(day), dtype=bool)
    spent = 0

    for row in day.itertuples():
        minute, segment = row.Index, row.segment
        for group, views, orders in pending[minute]:
            shows[group] += views
            buys[group] += orders

        estimates[minute] = buys / shows
        bid = min(budget - spent, target_cpa * estimates[minute, segment])
        if bid <= row.price:
            continue

        won[minute] = True
        spent += row.price
        show_at = minute + wait
        buy_at = minute + max(wait, row.lag)
        if show_at < len(day):
            pending[show_at].append((segment, 1, 0))
        if row.purchase and buy_at < len(day):
            pending[buy_at].append((segment, 0, 1))

    conversions = day.purchase[won].sum()
    predicted = estimates[day.index, day.segment]
    stats = {
        'conversions': conversions,
        'spend': spent,
        'cpa': spent / conversions if conversions else np.nan,
        'budget_pct': 100 * spent / budget,
        'over_cpa': spent > target_cpa * conversions,
        'mae_pp': 100 * np.mean(abs(predicted - day.true_cvr))
    }
    return stats, (day.price.to_numpy() * won).cumsum(), estimates
