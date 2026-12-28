"""Deterministic generator for a medium-sized relational finance SQLite database."""

from __future__ import annotations

import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "finance.db"

_FIRST_NAMES = [
    "Ava", "Liam", "Noah", "Emma", "Olivia", "Maya", "Lucas", "Ethan",
    "Sophia", "Amir", "Hana", "Zayd", "Nora", "Leo", "Chloe", "Omar",
    "Mila", "Julian", "Layla", "Daniel", "Priya", "Mateo", "Elena", "Samir",
]
_LAST_NAMES = [
    "Patel", "Chen", "Smith", "Garcia", "Kim", "Haddad", "Nguyen", "Johnson",
    "Brown", "Khan", "Silva", "Kowalski", "Rossi", "Park", "Alvarez", "Bennett",
    "Wright", "Foster", "Brooks", "Sato", "Ibrahim", "Moreau", "Fischer", "Murphy",
]
_COUNTRIES = ["US", "GB", "CA", "DE", "FR", "SG", "AE", "JP"]
_SEGMENTS = ["retail", "affluent", "business"]

_CATEGORIES: list[tuple[str, str, str | None]] = [
    ("Salary", "income", "Employment"),
    ("Dividends", "income", "Investments"),
    ("Consulting Revenue", "income", "Business"),
    ("Interest Income", "income", "Investments"),
    ("Groceries", "expense", "Living"),
    ("Dining", "expense", "Living"),
    ("Rent & Mortgage", "expense", "Housing"),
    ("Utilities", "expense", "Housing"),
    ("Travel", "expense", "Discretionary"),
    ("Software & SaaS", "expense", "Business"),
    ("Cloud Hosting", "expense", "Business"),
    ("Healthcare", "expense", "Living"),
    ("Shopping", "expense", "Discretionary"),
    ("Transportation", "expense", "Living"),
    ("Insurance", "expense", "Housing"),
    ("Internal Transfer", "transfer", None),
]

_MERCHANT_TEMPLATES: list[tuple[str, str, str]] = [
    ("Whole Foods", "Groceries", "5411"),
    ("Trader Joes", "Groceries", "5411"),
    ("Costco", "Groceries", "5411"),
    ("Carrefour", "Groceries", "5411"),
    ("Sweetgreen", "Dining", "5812"),
    ("Blue Bottle", "Dining", "5814"),
    ("Dishoom", "Dining", "5812"),
    ("Nobu", "Dining", "5812"),
    ("Avalon Residential", "Rent & Mortgage", "6513"),
    ("Greystar Properties", "Rent & Mortgage", "6513"),
    ("Con Edison", "Utilities", "4900"),
    ("Pacific Gas", "Utilities", "4900"),
    ("Delta Air Lines", "Travel", "4511"),
    ("United Airlines", "Travel", "4511"),
    ("Marriott Hotels", "Travel", "7011"),
    ("Airbnb", "Travel", "7011"),
    ("GitHub", "Software & SaaS", "5734"),
    ("Linear", "Software & SaaS", "5734"),
    ("Notion", "Software & SaaS", "5734"),
    ("Slack", "Software & SaaS", "5734"),
    ("Figma", "Software & SaaS", "5734"),
    ("AWS", "Cloud Hosting", "7372"),
    ("Cloudflare", "Cloud Hosting", "7372"),
    ("Google Cloud", "Cloud Hosting", "7372"),
    ("CVS Pharmacy", "Healthcare", "5912"),
    ("One Medical", "Healthcare", "8011"),
    ("Amazon", "Shopping", "5942"),
    ("Apple Store", "Shopping", "5732"),
    ("Uniqlo", "Shopping", "5651"),
    ("Uber", "Transportation", "4121"),
    ("Lyft", "Transportation", "4121"),
    ("Shell Oil", "Transportation", "5541"),
    ("Geico", "Insurance", "6300"),
    ("Allianz", "Insurance", "6300"),
    ("Stripe Payout", "Consulting Revenue", "7399"),
    ("Employer Payroll", "Salary", "8999"),
    ("Vanguard Distribution", "Dividends", "6211"),
    ("Treasury Direct", "Interest Income", "6011"),
    ("Internal Desk", "Internal Transfer", "6012"),
]

_SECURITIES: list[tuple[str, str, str, str, float]] = [
    ("AAPL", "Apple Inc.", "equity", "Technology", 228.40),
    ("MSFT", "Microsoft Corp.", "equity", "Technology", 436.15),
    ("GOOGL", "Alphabet Inc.", "equity", "Technology", 192.30),
    ("AMZN", "Amazon.com Inc.", "equity", "Consumer", 214.80),
    ("NVDA", "NVIDIA Corp.", "equity", "Technology", 138.60),
    ("META", "Meta Platforms Inc.", "equity", "Technology", 598.25),
    ("BRK.B", "Berkshire Hathaway", "equity", "Financials", 468.90),
    ("JPM", "JPMorgan Chase", "equity", "Financials", 242.10),
    ("V", "Visa Inc.", "equity", "Financials", 318.70),
    ("JNJ", "Johnson & Johnson", "equity", "Healthcare", 156.40),
    ("UNH", "UnitedHealth Group", "equity", "Healthcare", 512.00),
    ("XOM", "Exxon Mobil Corp.", "equity", "Energy", 118.25),
    ("PG", "Procter & Gamble", "equity", "Consumer", 171.80),
    ("COST", "Costco Wholesale", "equity", "Consumer", 932.50),
    ("TSM", "TSMC ADR", "equity", "Technology", 204.60),
    ("ASML", "ASML Holding", "equity", "Technology", 748.90),
    ("SPY", "SPDR S&P 500 ETF", "etf", "Broad Market", 594.20),
    ("VOO", "Vanguard S&P 500 ETF", "etf", "Broad Market", 545.80),
    ("VTI", "Vanguard Total Stock ETF", "etf", "Broad Market", 294.15),
    ("QQQ", "Invesco QQQ Trust", "etf", "Technology", 518.40),
    ("VXUS", "Vanguard Total Intl ETF", "etf", "International", 64.30),
    ("SCHD", "Schwab US Dividend ETF", "etf", "Dividend", 28.90),
    ("ARKK", "ARK Innovation ETF", "etf", "Growth", 57.10),
    ("IWM", "iShares Russell 2000 ETF", "etf", "Small Cap", 229.40),
    ("BND", "Vanguard Total Bond ETF", "bond", "Fixed Income", 73.15),
    ("AGG", "iShares Core US Aggregate", "bond", "Fixed Income", 98.40),
    ("TLT", "iShares 20+ Yr Treasury", "bond", "Government", 91.20),
    ("IEF", "iShares 7-10 Yr Treasury", "bond", "Government", 94.65),
    ("SHY", "iShares 1-3 Yr Treasury", "bond", "Government", 82.10),
    ("LQD", "iShares Investment Grade", "bond", "Corporate", 108.35),
    ("HYG", "iShares High Yield Corp", "bond", "Corporate", 79.60),
    ("TIP", "iShares TIPS Bond ETF", "bond", "Inflation", 107.90),
    ("MUB", "iShares National Muni", "bond", "Municipal", 106.45),
    ("SGOV", "iShares 0-3 Mo Treasury", "cash", "Money Market", 100.42),
    ("VMFXX", "Vanguard Federal MMF", "cash", "Money Market", 1.00),
    ("GLD", "SPDR Gold Shares", "etf", "Commodities", 248.30),
    ("SLV", "iShares Silver Trust", "etf", "Commodities", 28.75),
    ("VNQ", "Vanguard Real Estate ETF", "etf", "Real Estate", 92.80),
    ("KO", "Coca-Cola Co.", "equity", "Consumer", 63.40),
    ("LIN", "Linde plc", "equity", "Materials", 448.20),
]

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    country TEXT NOT NULL,
    segment TEXT NOT NULL CHECK (segment IN ('retail', 'affluent', 'business')),
    credit_score INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
    created_at TEXT NOT NULL
);

CREATE TABLE accounts (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    account_number TEXT NOT NULL UNIQUE,
    account_type TEXT NOT NULL CHECK (account_type IN ('checking', 'savings', 'credit', 'investment')),
    currency TEXT NOT NULL DEFAULT 'USD',
    balance REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'frozen', 'closed')),
    opened_at TEXT NOT NULL
);

CREATE TABLE categories (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('income', 'expense', 'transfer')),
    parent_category TEXT
);

CREATE TABLE merchants (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    category_id INTEGER NOT NULL REFERENCES categories(id),
    country TEXT NOT NULL,
    mcc_code TEXT NOT NULL
);

CREATE TABLE transactions (
    id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(id),
    merchant_id INTEGER REFERENCES merchants(id),
    category_id INTEGER NOT NULL REFERENCES categories(id),
    amount REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    direction TEXT NOT NULL CHECK (direction IN ('debit', 'credit')),
    status TEXT NOT NULL CHECK (status IN ('posted', 'pending', 'reversed')),
    description TEXT NOT NULL,
    occurred_at TEXT NOT NULL
);

CREATE TABLE loans (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    account_id INTEGER NOT NULL REFERENCES accounts(id),
    loan_type TEXT NOT NULL CHECK (loan_type IN ('mortgage', 'auto', 'personal', 'business')),
    principal REAL NOT NULL,
    interest_rate REAL NOT NULL,
    term_months INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'paid_off', 'delinquent')),
    originated_at TEXT NOT NULL
);

CREATE TABLE loan_payments (
    id INTEGER PRIMARY KEY,
    loan_id INTEGER NOT NULL REFERENCES loans(id),
    amount REAL NOT NULL,
    principal_portion REAL NOT NULL,
    interest_portion REAL NOT NULL,
    paid_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('paid', 'late', 'missed'))
);

CREATE TABLE securities (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    asset_class TEXT NOT NULL CHECK (asset_class IN ('equity', 'etf', 'bond', 'cash')),
    sector TEXT NOT NULL,
    last_price REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD'
);

CREATE TABLE holdings (
    id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(id),
    security_id INTEGER NOT NULL REFERENCES securities(id),
    quantity REAL NOT NULL,
    avg_cost REAL NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (account_id, security_id)
);

CREATE TABLE budgets (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    category_id INTEGER NOT NULL REFERENCES categories(id),
    month TEXT NOT NULL,
    limit_amount REAL NOT NULL,
    UNIQUE (customer_id, category_id, month)
);

CREATE INDEX idx_accounts_customer_id ON accounts(customer_id);
CREATE INDEX idx_transactions_account_occurred ON transactions(account_id, occurred_at);
CREATE INDEX idx_transactions_category_id ON transactions(category_id);
CREATE INDEX idx_loans_customer_id ON loans(customer_id);
CREATE INDEX idx_loan_payments_loan_id ON loan_payments(loan_id);
CREATE INDEX idx_holdings_account_id ON holdings(account_id);
CREATE INDEX idx_budgets_customer_month ON budgets(customer_id, month);

CREATE VIEW v_account_summary AS
SELECT
    a.id AS account_id,
    a.customer_id,
    a.account_number,
    a.account_type,
    a.currency,
    a.balance,
    a.status,
    COUNT(t.id) AS transaction_count,
    ROUND(COALESCE(SUM(CASE WHEN t.direction = 'credit' THEN t.amount ELSE 0 END), 0), 2) AS total_credits,
    ROUND(COALESCE(SUM(CASE WHEN t.direction = 'debit' THEN t.amount ELSE 0 END), 0), 2) AS total_debits
FROM accounts a
LEFT JOIN transactions t ON t.account_id = a.id
GROUP BY a.id;

CREATE VIEW v_customer_net_worth AS
SELECT
    c.id AS customer_id,
    c.full_name,
    c.segment,
    ROUND(COALESCE(acct.cash_balance, 0), 2) AS cash_balance,
    ROUND(COALESCE(h.holdings_value, 0), 2) AS holdings_value,
    ROUND(COALESCE(l.loan_principal, 0), 2) AS loan_principal,
    ROUND(
        COALESCE(acct.cash_balance, 0)
        + COALESCE(h.holdings_value, 0)
        - COALESCE(l.loan_principal, 0),
        2
    ) AS net_worth
FROM customers c
LEFT JOIN (
    SELECT customer_id, SUM(balance) AS cash_balance
    FROM accounts
    GROUP BY customer_id
) acct ON acct.customer_id = c.id
LEFT JOIN (
    SELECT a.customer_id, SUM(h.quantity * s.last_price) AS holdings_value
    FROM holdings h
    JOIN accounts a ON a.id = h.account_id
    JOIN securities s ON s.id = h.security_id
    GROUP BY a.customer_id
) h ON h.customer_id = c.id
LEFT JOIN (
    SELECT customer_id, SUM(principal) AS loan_principal
    FROM loans
    WHERE status != 'paid_off'
    GROUP BY customer_id
) l ON l.customer_id = c.id;
"""


def build_finance_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    seed: int = 42,
    overwrite: bool = True,
) -> Path:
    """Create and populate a medium relational finance SQLite database."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Database already exists at {path}")
        path.unlink()

    rng = random.Random(seed)
    base_dt = datetime(2025, 1, 1, 9, 0, 0)

    conn = sqlite3.connect(path)
    try:
        conn.executescript(_SCHEMA_SQL)

        # 1. Categories
        conn.executemany(
            "INSERT INTO categories (id, name, kind, parent_category) VALUES (?, ?, ?, ?)",
            [
                (i, name, kind, parent)
                for i, (name, kind, parent) in enumerate(_CATEGORIES, start=1)
            ],
        )
        cat_id_by_name = {name: i for i, (name, _, _) in enumerate(_CATEGORIES, start=1)}
        cat_kind_by_id = {i: kind for i, (_, kind, _) in enumerate(_CATEGORIES, start=1)}

        # 2. Merchants (expand templates across countries for ~80 merchants)
        merchants: list[tuple[int, str, int, str, str]] = []
        mid = 1
        for m_name, cat_name, mcc in _MERCHANT_TEMPLATES:
            merchants.append((mid, m_name, cat_id_by_name[cat_name], "US", mcc))
            mid += 1
        for suffix_country in ("UK", "EU"):
            for m_name, cat_name, mcc in _MERCHANT_TEMPLATES[:20]:
                merchants.append(
                    (mid, f"{m_name} {suffix_country}", cat_id_by_name[cat_name], suffix_country, mcc)
                )
                mid += 1
        conn.executemany(
            "INSERT INTO merchants (id, name, category_id, country, mcc_code) VALUES (?, ?, ?, ?, ?)",
            merchants,
        )

        # 3. Customers (200)
        customers: list[tuple[int, str, str, str, str, int, str]] = []
        for cid in range(1, 201):
            first = rng.choice(_FIRST_NAMES)
            last = rng.choice(_LAST_NAMES)
            full_name = f"{first} {last}"
            email = f"{first.lower()}.{last.lower()}.{cid}@example-fin.test"
            country = rng.choice(_COUNTRIES)
            segment = rng.choices(_SEGMENTS, weights=[0.6, 0.25, 0.15])[0]
            credit_score = max(300, min(850, int(rng.gauss(715, 65))))
            created_at = (base_dt - timedelta(days=rng.randint(30, 1200))).isoformat()
            customers.append((cid, full_name, email, country, segment, credit_score, created_at))
        conn.executemany(
            """
            INSERT INTO customers (id, full_name, email, country, segment, credit_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            customers,
        )

        # 4. Accounts (~420)
        accounts: list[tuple[int, int, str, str, str, float, str, str]] = []
        investment_account_ids: list[int] = []
        customer_primary_account: dict[int, int] = {}
        aid = 1
        for cid in range(1, 201):
            acct_types = ["checking", "savings"]
            if rng.random() < 0.55:
                acct_types.append("investment")
            if rng.random() < 0.45:
                acct_types.append("credit")
            for acct_type in acct_types:
                if acct_type == "checking":
                    balance = round(rng.uniform(500, 45_000), 2)
                elif acct_type == "savings":
                    balance = round(rng.uniform(1_000, 180_000), 2)
                elif acct_type == "investment":
                    balance = round(rng.uniform(2_000, 75_000), 2)
                else:
                    balance = round(-rng.uniform(0, 18_000), 2)
                status = rng.choices(["active", "frozen", "closed"], weights=[0.92, 0.05, 0.03])[0]
                opened_at = (base_dt - timedelta(days=rng.randint(15, 1100))).date().isoformat()
                acct_num = f"FIN-{cid:04d}-{aid:05d}"
                accounts.append((aid, cid, acct_num, acct_type, "USD", balance, status, opened_at))
                if acct_type == "checking":
                    customer_primary_account[cid] = aid
                if acct_type == "investment":
                    investment_account_ids.append(aid)
                aid += 1
        conn.executemany(
            """
            INSERT INTO accounts (id, customer_id, account_number, account_type, currency, balance, status, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            accounts,
        )

        # 5. Securities (40)
        securities = [
            (i, ticker, name, asset_class, sector, price, "USD")
            for i, (ticker, name, asset_class, sector, price) in enumerate(_SECURITIES, start=1)
        ]
        conn.executemany(
            """
            INSERT INTO securities (id, ticker, name, asset_class, sector, last_price, currency)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            securities,
        )

        # 6. Holdings (~450)
        holdings: list[tuple[int, int, int, float, float, str]] = []
        hid = 1
        for acct_id in investment_account_ids:
            count = rng.randint(2, 6)
            for sec_id in rng.sample(range(1, len(securities) + 1), k=count):
                last_price = securities[sec_id - 1][5]
                qty = round(rng.uniform(1.0, 120.0), 3)
                avg_cost = round(last_price * rng.uniform(0.75, 1.18), 2)
                updated_at = (base_dt + timedelta(days=rng.randint(0, 680))).isoformat()
                holdings.append((hid, acct_id, sec_id, qty, avg_cost, updated_at))
                hid += 1
        conn.executemany(
            """
            INSERT INTO holdings (id, account_id, security_id, quantity, avg_cost, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            holdings,
        )

        # 7. Transactions (6,000)
        tx_rows: list[tuple[int, int, int | None, int, float, str, str, str, str, str]] = []
        all_account_ids = [a[0] for a in accounts]
        for tid in range(1, 6001):
            acct_id = rng.choice(all_account_ids)
            merchant = rng.choice(merchants)
            m_id, m_name, cat_id, _, _ = merchant
            kind = cat_kind_by_id[cat_id]
            if kind == "income":
                direction = "credit"
                amount = round(rng.uniform(450, 9_500), 2)
            elif kind == "transfer":
                direction = rng.choice(["debit", "credit"])
                amount = round(rng.uniform(100, 4_000), 2)
                m_id = None
            else:
                direction = "debit"
                amount = round(rng.lognormvariate(4.2, 1.05), 2)
                amount = min(amount, 12_000.0)
            status = rng.choices(["posted", "pending", "reversed"], weights=[0.92, 0.06, 0.02])[0]
            occurred_at = (
                base_dt + timedelta(days=rng.randint(0, 700), minutes=rng.randint(0, 1439))
            ).isoformat()
            desc = f"{m_name} {'refund' if status == 'reversed' else direction}"
            tx_rows.append(
                (tid, acct_id, m_id, cat_id, amount, "USD", direction, status, desc, occurred_at)
            )
        conn.executemany(
            """
            INSERT INTO transactions (
                id, account_id, merchant_id, category_id, amount, currency,
                direction, status, description, occurred_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            tx_rows,
        )

        # 8. Loans (120) & Loan Payments (1,200)
        loans: list[tuple[int, int, int, str, float, float, int, str, str]] = []
        loan_payments: list[tuple[int, int, float, float, float, str, str]] = []
        lpid = 1
        for lid, cid in enumerate(rng.sample(range(1, 201), k=120), start=1):
            loan_type = rng.choices(
                ["mortgage", "auto", "personal", "business"],
                weights=[0.35, 0.3, 0.2, 0.15],
            )[0]
            if loan_type == "mortgage":
                principal = round(rng.uniform(180_000, 750_000), 2)
                rate = round(rng.uniform(3.2, 7.1), 2)
                term = rng.choice([180, 360])
            elif loan_type == "auto":
                principal = round(rng.uniform(12_000, 58_000), 2)
                rate = round(rng.uniform(3.9, 8.9), 2)
                term = rng.choice([36, 48, 60, 72])
            elif loan_type == "business":
                principal = round(rng.uniform(25_000, 250_000), 2)
                rate = round(rng.uniform(5.5, 11.5), 2)
                term = rng.choice([36, 60, 84])
            else:
                principal = round(rng.uniform(3_000, 35_000), 2)
                rate = round(rng.uniform(6.5, 15.9), 2)
                term = rng.choice([24, 36, 48, 60])
            status = rng.choices(["active", "paid_off", "delinquent"], weights=[0.82, 0.13, 0.05])[0]
            originated = date(2024, 1, 1) + timedelta(days=rng.randint(0, 500))
            loans.append(
                (lid, cid, customer_primary_account[cid], loan_type, principal, rate, term, status, originated.isoformat())
            )
            monthly = round(principal * (rate / 1200) / (1 - (1 + rate / 1200) ** (-term)), 2)
            for p_idx in range(10):
                paid_date = originated + timedelta(days=30 * (p_idx + 1))
                interest_part = round(principal * (rate / 1200) * 0.9, 2)
                interest_part = min(interest_part, round(monthly * 0.85, 2))
                principal_part = round(monthly - interest_part, 2)
                p_status = rng.choices(["paid", "late", "missed"], weights=[0.9, 0.07, 0.03])[0]
                loan_payments.append(
                    (lpid, lid, monthly, principal_part, interest_part, paid_date.isoformat(), p_status)
                )
                lpid += 1

        conn.executemany(
            """
            INSERT INTO loans (
                id, customer_id, account_id, loan_type, principal, interest_rate,
                term_months, status, originated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            loans,
        )
        conn.executemany(
            """
            INSERT INTO loan_payments (
                id, loan_id, amount, principal_portion, interest_portion, paid_at, status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            loan_payments,
        )

        # 9. Budgets (300)
        expense_cat_ids = [cid for cid, kind in cat_kind_by_id.items() if kind == "expense"]
        months = [f"2026-{m:02d}" for m in range(1, 7)]
        budgets: list[tuple[int, int, int, str, float]] = []
        bid = 1
        seen_budget: set[tuple[int, int, str]] = set()
        while len(budgets) < 300:
            cid = rng.randint(1, 200)
            cat_id = rng.choice(expense_cat_ids)
            month = rng.choice(months)
            key = (cid, cat_id, month)
            if key in seen_budget:
                continue
            seen_budget.add(key)
            limit_amount = round(rng.uniform(150, 3_500), 2)
            budgets.append((bid, cid, cat_id, month, limit_amount))
            bid += 1
        conn.executemany(
            "INSERT INTO budgets (id, customer_id, category_id, month, limit_amount) VALUES (?, ?, ?, ?, ?)",
            budgets,
        )

        conn.commit()
    finally:
        conn.close()

    return path


if __name__ == "__main__":
    created = build_finance_db()
    print(f"Created finance SQLite database at {created}")
