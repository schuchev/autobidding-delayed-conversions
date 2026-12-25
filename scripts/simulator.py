"""Учебный симулятор аукционов первой цены и задержанных покупок."""
from dataclasses import dataclass
import argparse
import math
import random

# Одна кампания соответствует одному seed. Выборки не пересекаются.
TRAIN_SEEDS = tuple(range(60))
VALIDATION_SEEDS = tuple(range(1000, 1020))
TEST_SEEDS = tuple(range(2000, 2040))


@dataclass(frozen=True)
class Impression:
    hour: int
    probability: float
    competitor_bid: float
    purchase: bool
    delay: float


def make_campaign(seed, hours=168, auctions_per_hour=1000, mean_delay=6.0,
                  conversion_multiplier_after_midpoint=1.0):
    if mean_delay < 0:
        raise ValueError('Задержка не может быть отрицательной')
    if not 0 <= conversion_multiplier_after_midpoint <= 1:
        raise ValueError('Множитель вероятности покупки должен быть от 0 до 1')
    rng = random.Random(seed)
    stream = []
    for hour in range(hours):
        for _ in range(auctions_per_hour):
            probability = rng.uniform(0.005, 0.025)
            competitor_bid = rng.uniform(0.0, 0.2)
            # Прогноз остаётся прежним, но после середины кампании качество
            # трафика может упасть. Одно случайное число связывает сценарии.
            true_probability = probability * (conversion_multiplier_after_midpoint
                                                if hour >= hours // 2 else 1.0)
            purchase = rng.random() < true_probability
            # Одинаковое случайное число при разных средних задержках сохраняет
            # остальные характеристики потока между сценариями.
            delay = rng.expovariate(1.0) * mean_delay
            stream.append(Impression(hour, probability, competitor_bid, purchase, delay))
    return stream


def constant_bid(probability, remaining, value):
    return min(value, remaining)


def linear_bid(probability, remaining, value):
    return min(value * probability, remaining)


def simulate(stream, budget, bid_fn, parameter, horizon_hours):
    """Стратегии передаются только прогноз и остаток, не будущие события."""
    if budget < 0 or parameter < 0:
        raise ValueError('Бюджет и параметр ставки должны быть неотрицательными')
    spend, wins, purchase_times = 0.0, 0, []
    for impression in stream:
        remaining = max(0.0, budget - spend)
        if remaining <= 0:
            break
        bid = max(0.0, min(bid_fn(impression.probability, remaining, parameter), remaining))
        if bid > 0 and bid >= impression.competitor_bid:
            spend += bid  # первая цена: платим собственную ставку
            wins += 1
            if impression.purchase:
                purchase_times.append(impression.hour + impression.delay)
    registered = sum(time <= horizon_hours for time in purchase_times)
    return dict(wins=wins, spend=spend, purchases_registered_at_end=registered,
                purchases_final=len(purchase_times), late_purchases=len(purchase_times)-registered,
                final_cpa=spend / len(purchase_times) if purchase_times else None)


def simulate_adaptive(stream, budget, target_cpa, initial_k, step, horizon_hours, wait_hours=0):
    """Обновляем k по показам не моложе wait_hours и известным покупкам."""
    if budget < 0 or target_cpa <= 0 or initial_k <= 0 or not 0 < step < 1 or wait_hours < 0:
        raise ValueError('Некорректные параметры кампании или стратегии')
    k = initial_k
    spend = 0.0
    wins = []  # (час показа, расход, время регистрации покупки или None)
    trace = []
    position = 0
    for hour in range(horizon_hours):
        while position < len(stream) and stream[position].hour == hour:
            impression = stream[position]
            position += 1
            remaining = max(0.0, budget - spend)
            bid = linear_bid(impression.probability, remaining, k)
            if bid > 0 and bid >= impression.competitor_bid:
                spend += bid
                registration = hour + impression.delay if impression.purchase else None
                wins.append((hour, bid, registration))

        # На границе часа видны только покупки, которые успели зарегистрироваться.
        now = hour + 1
        registered = sum(registration is not None and registration <= now
                         for _, _, registration in wins)
        eligible = [(cost, registration) for shown_hour, cost, registration in wins
                    if now - shown_hour >= wait_hours]
        eligible_spend = sum(cost for cost, _ in eligible)
        eligible_registered = sum(registration is not None and registration <= now
                                  for _, registration in eligible)
        old_k = k
        if spend < budget:
            if eligible and eligible_spend > target_cpa * eligible_registered:
                k *= 1 - step
            elif eligible and eligible_spend < target_cpa * eligible_registered:
                k *= 1 + step
        trace.append(dict(hour=now, spend=spend, registered=registered,
                          eligible_spend=eligible_spend, eligible_registered=eligible_registered,
                          eventual_purchases=sum(registration is not None
                                                 for _, _, registration in wins),
                          k_used=old_k, k_next=k))

    final_purchases = sum(registration is not None for _, _, registration in wins)
    return dict(wins=len(wins), spend=spend, purchases_final=final_purchases,
                registered_at_end=trace[-1]['registered'] if trace else 0,
                final_cpa=spend / final_purchases if final_purchases else None,
                trace=trace)


def simulate_paced(stream, budget, target_cpa, initial_k, cpa_step, pacing_step,
                   horizon_hours, wait_hours=0, min_k=0.1, max_k=10.0):
    """Учебный контроллер: целевой CPA и темп расхода, обновление раз в час."""
    if (budget <= 0 or target_cpa <= 0 or horizon_hours <= 0 or wait_hours < 0
            or cpa_step < 0 or pacing_step < 0 or not 0 < min_k <= initial_k <= max_k):
        raise ValueError('Некорректные параметры кампании или контроллера')
    k, spend, position = initial_k, 0.0, 0
    wins, trace = [], []
    for hour in range(horizon_hours):
        while position < len(stream) and stream[position].hour == hour:
            impression = stream[position]
            position += 1
            bid = linear_bid(impression.probability, max(0.0, budget - spend), k)
            if bid > 0 and bid >= impression.competitor_bid:
                spend += bid
                registration = hour + impression.delay if impression.purchase else None
                wins.append((hour, bid, registration))

        now = hour + 1
        eligible = [(cost, registration) for shown_hour, cost, registration in wins
                    if now - shown_hour >= wait_hours]
        eligible_spend = sum(cost for cost, _ in eligible)
        registered = sum(registration is not None and registration <= now
                         for _, registration in eligible)
        # Нормированное отклонение: положительно, если известный CPA ниже цели.
        cpa_signal = (max(-1.0, min(1.0, (target_cpa * registered - eligible_spend)
                                        / eligible_spend)) if eligible_spend > 0 else 0.0)
        # Положительное значение означает опережение равномерного плана расходов.
        pacing_error = spend / budget - now / horizon_hours
        old_k = k
        if spend < budget - 1e-8:
            k = min(max_k, max(min_k, k * math.exp(cpa_step * cpa_signal
                                                    - pacing_step * pacing_error)))
        trace.append(dict(hour=now, spend=spend, eligible_spend=eligible_spend,
                          eligible_registered=registered, cpa_signal=cpa_signal,
                          pacing_error=pacing_error, k_used=old_k, k_next=k))
    purchases = sum(registration is not None for _, _, registration in wins)
    return dict(wins=len(wins), spend=spend, purchases_final=purchases,
                final_cpa=spend / purchases if purchases else None, trace=trace)


def main():
    parser = argparse.ArgumentParser(description='Пример искусственной рекламной кампании')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hours', type=int, default=168)
    parser.add_argument('--auctions-per-hour', type=int, default=1000)
    parser.add_argument('--budget', type=float, default=1000.0)
    parser.add_argument('--mean-delay', type=float, default=6.0)
    args = parser.parse_args()
    stream = make_campaign(args.seed, args.hours, args.auctions_per_hour, args.mean_delay)
    for name, fn, parameter in [('Постоянная ставка', constant_bid, 0.08),
                                ('Линейная ставка', linear_bid, 5.0)]:
        r = simulate(stream, args.budget, fn, parameter, args.hours)
        print(f'\n{name}: параметр = {parameter}')
        print(f"  Выиграно показов: {r['wins']}")
        print(f"  Расход: {r['spend']:.2f} из {args.budget:.2f}")
        print(f"  Покупки к концу кампании: {r['purchases_registered_at_end']}")
        print(f"  Поздние покупки: {r['late_purchases']}")
        print(f"  Все покупки: {r['purchases_final']}")
        cpa = r['final_cpa']
        print(f'  Итоговый CPA: {cpa:.2f}' if cpa is not None else '  Итоговый CPA: не определён')

    for wait in (0, 6):
        adaptive = simulate_adaptive(stream, args.budget, target_cpa=5.0,
                                     initial_k=5.0, step=0.05, horizon_hours=args.hours,
                                     wait_hours=wait)
        print(f'\nАдаптивная ставка: ожидание = {wait} ч, целевой CPA = 5')
        print(f"  Выиграно показов: {adaptive['wins']}")
        print(f"  Расход: {adaptive['spend']:.2f} из {args.budget:.2f}")
        print(f"  Покупки к концу кампании: {adaptive['registered_at_end']}")
        print(f"  Все покупки: {adaptive['purchases_final']}")
        cpa = adaptive['final_cpa']
        print(f'  Итоговый CPA: {cpa:.2f}' if cpa is not None else '  Итоговый CPA: не определён')
        print('  Первые 7 обновлений:')
        for row in adaptive['trace'][:7]:
            print(f"    час {row['hour']}: расход для решения={row['eligible_spend']:.2f}, "
                  f"покупок для решения={row['eligible_registered']}, "
                  f"k: {row['k_used']:.3f} → {row['k_next']:.3f}")


if __name__ == '__main__':
    main()
