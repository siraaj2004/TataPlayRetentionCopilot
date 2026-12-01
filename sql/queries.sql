
-- 1. Total subscribers
SELECT COUNT(*) AS total_subscribers
FROM subscribers;

-- 2. Total revenue
SELECT SUM(recharge_amount) AS total_revenue
FROM recharges
WHERE recharge_amount >= 0;

-- 3. Plan-wise revenue
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(r.recharge_id) AS total_recharges,
    COALESCE(SUM(r.recharge_amount), 0) AS total_revenue
FROM plans p
LEFT JOIN recharges r
    ON p.plan_id = r.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue DESC;

-- 4. Subscribers by plan
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS total_subscribers
FROM plans p
LEFT JOIN subscribers s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY total_subscribers DESC;
