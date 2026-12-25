import sqlite3
from pathlib import Path

# The tables. Prices are in halalas (100 halalas = 1 SAR), so there are no decimals.
SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
  customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS products (
  product_id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
  returnable_if_opened INTEGER NOT NULL CHECK (returnable_if_opened IN (0,1)));
CREATE TABLE IF NOT EXISTS orders (
  order_id INTEGER PRIMARY KEY,
  customer_id INTEGER NOT NULL REFERENCES customers,
  order_date TEXT NOT NULL, delivered_date TEXT,
  status TEXT NOT NULL CHECK (status IN ('processing','shipped','delivered')),
  payment_method TEXT NOT NULL CHECK (payment_method IN ('mada','card','cod')));
CREATE TABLE IF NOT EXISTS order_items (
  item_id INTEGER PRIMARY KEY,
  order_id INTEGER NOT NULL REFERENCES orders,
  product_id INTEGER NOT NULL REFERENCES products,
  quantity INTEGER NOT NULL CHECK (quantity > 0),
  unit_price_halalas INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
  ticket_id INTEGER PRIMARY KEY,
  order_id INTEGER REFERENCES orders,  -- NULL when the customer gives no order ID
  message TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open'
    CHECK (status IN ('open','pending_approval','escalated','closed')),
  decision TEXT CHECK (decision IN ('approve','reject','escalate','needs_approval')),
  reason TEXT, policy_ref TEXT,
  -- The refund a human must approve; filled only when a refund is held.
  pending_item_id INTEGER REFERENCES order_items,
  pending_quantity INTEGER CHECK (pending_quantity > 0),
  -- pending_approval always means a held refund, never an escalation.
  CHECK (status != 'pending_approval' OR decision IS 'needs_approval'));
CREATE TABLE IF NOT EXISTS refunds (
  refund_id INTEGER PRIMARY KEY,
  ticket_id INTEGER NOT NULL UNIQUE REFERENCES tickets,
  item_id INTEGER NOT NULL REFERENCES order_items,
  quantity INTEGER NOT NULL CHECK (quantity > 0),
  amount_halalas INTEGER NOT NULL CHECK (amount_halalas > 0),
  approved_by TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
"""

# Fictional data.
customers = [  # id, name, city
    (1, "Sara", "Riyadh"), (2, "Khalid", "Jeddah"), (3, "Noura", "Dammam"),
    (4, "Fahad", "Riyadh"), (5, "Reem", "Abha"),
]
products = [  # id, name, category, returnable_if_opened
    (1, "Vitamin C Serum", "skincare", 0),
    (2, "Hair Dryer", "devices", 1),
    (3, "LED Face Mask", "devices", 1),
    (4, "Sunscreen SPF50", "skincare", 0),
    (5, "Makeup Brush Set", "accessories", 0),
]
orders = [  # id, customer, order date, delivery date, status, payment method
    (1001, 1, "2026-12-15", "2026-12-18", "delivered", "mada"),
    (1002, 2, "2026-11-16", "2026-11-20", "delivered", "card"),
    (1003, 3, "2026-12-14", "2026-12-17", "delivered", "mada"),
    (1004, 1, "2026-12-16", "2026-12-19", "delivered", "cod"),
    (1005, 2, "2026-12-20", None, "shipped", "card"),
    (1006, 4, "2026-12-11", "2026-12-14", "delivered", "mada"),
    (1007, 5, "2026-12-21", None, "processing", "cod"),
    (1008, 4, "2026-12-17", "2026-12-20", "delivered", "card"),
]
order_items = [  # id, order, product, qty, price in halalas
    (1, 1001, 2, 1, 18900), (2, 1002, 2, 1, 18900), (3, 1003, 3, 1, 89900),
    (4, 1004, 1, 2, 12000), (5, 1005, 1, 1, 12000), (6, 1006, 4, 1, 9500),
    (7, 1007, 5, 1, 14900), (8, 1008, 4, 2, 9500), (9, 1008, 5, 1, 14900),
]

# Additional fictional orders for evaluation boundary cases.
orders.extend([
    (2002, 2, "2026-12-10", "2026-12-13", "delivered", "card"),
    (2007, 3, "2026-12-15", "2026-12-18", "delivered", "mada"),
    (2008, 4, "2026-12-15", "2026-12-18", "delivered", "card"),
    (2010, 5, "2026-12-16", None, "delivered", "mada"),
    (2012, 1, "2026-12-07", "2026-12-10", "delivered", "cod"),
    (2013, 2, "2026-12-15", "2026-12-18", "delivered", "card"),
])
order_items.extend([  # id, order, product, quantity, unit price in halalas
    (10, 2002, 1, 1, 12000),
    (11, 2007, 2, 1, 50100),
    (12, 2008, 2, 1, 50000),
    (13, 2010, 2, 1, 18900),
    (14, 2012, 1, 1, 12000),
    (15, 2013, 3, 1, 70000),
])

# Keep the database beside this script regardless of the working directory.
DB_PATH = Path(__file__).resolve().parent / "returns.db"
connection = sqlite3.connect(DB_PATH)
connection.execute("PRAGMA foreign_keys = ON")
connection.executescript(SCHEMA)

with connection:  # commits on success, rolls back on error
    for table, rows in [("customers", customers), ("products", products),
                        ("orders", orders), ("order_items", order_items)]:
        # One "?" per column. OR IGNORE skips rows that exist, so running this twice is safe.
        marks = ",".join("?" * len(rows[0]))
        connection.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({marks})", rows)

# Print how many rows each table has.
for table in ("customers", "products", "orders", "order_items"):
    count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"{table}: {count} rows")

connection.close()
