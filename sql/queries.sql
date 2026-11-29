-- Q1: revenue by plan (successful recharges only).
-- INNER JOIN recharges, subscribers and plans; per plan_name the total and
-- average successful recharge amount and the number of distinct subscribers.
SELECT p.plan_name,
       SUM(r.amount_inr) AS total_revenue,
       ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
       COUNT(DISTINCT r.subscriber_id) AS n_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;

-- Q2: subscribers who never successfully recharged.
-- LEFT JOIN subscribers to their successful recharges and keep rows where
-- the recharge key IS NULL.
SELECT s.subscriber_id, s.city, s.plan_id, s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
       ON s.subscriber_id = r.subscriber_id
      AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3: ranking within a city.
-- Total the successful recharge amount per subscriber, then show RANK(),
-- DENSE_RANK() and ROW_NUMBER() side by side, each OVER
-- (PARTITION BY city ORDER BY total DESC). ROW_NUMBER() ties are broken
-- by subscriber_id so the order is deterministic.
SELECT s.city,
       s.subscriber_id,
       SUM(r.amount_inr) AS total,
       RANK() OVER (PARTITION BY s.city ORDER BY SUM(r.amount_inr) DESC) AS rnk,
       DENSE_RANK() OVER (PARTITION BY s.city ORDER BY SUM(r.amount_inr) DESC) AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY s.city ORDER BY SUM(r.amount_inr) DESC, s.subscriber_id) AS row_num
FROM subscribers s
INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
WHERE r.status = 'success'
GROUP BY s.city, s.subscriber_id
ORDER BY s.city, total DESC, s.subscriber_id;

-- Q4: running total for subscriber TP00010 (successful recharges only).
SELECT recharge_id,
       recharge_date,
       amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
