from main import HOUR


def prepare_labels(db, cutoff):
    # Признаки используют события до T включительно, метки берутся из (T, T + 24 ч].
    db.execute("""
        CREATE TEMP TABLE labels AS
        WITH messages AS (
            SELECT DISTINCT user_id, item_id
            FROM history
            WHERE event_type = 'first_text_message'
              AND event_time_offset_us > $1 AND event_time_offset_us <= $2
        )
        SELECT r.request_id, m.item_id
        FROM messages m
        JOIN items i USING (item_id)
        JOIN requests r USING (user_id, microcat_id, region_id)
        ANTI JOIN contacts c ON c.user_id = m.user_id AND c.item_id = m.item_id
        WHERE m.item_id <> r.anchor_item_id
    """, [cutoff, cutoff + 24 * HOUR])
    db.execute("""
        CREATE TEMP TABLE label_counts AS
        SELECT request_id, count(*) AS n FROM labels GROUP BY request_id
    """)
    # Ранжируем только запросы с метками, остальные дают ноль при общем усреднении.
    db.execute("""
        CREATE TEMP VIEW active_requests AS
        SELECT r.* FROM requests r SEMI JOIN label_counts USING (request_id)
    """)
