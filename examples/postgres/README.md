# PostgreSQL Example

Uses `superquery`'s internal SQLAlchemy engine (pass a `postgresql+psycopg://` URL directly).

## Install

```bash
pip install "superquery[sqlalchemy]" psycopg[binary]
```

## Configure

Set `DATABASE_URL` in your environment or `.env`:

```bash
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/finance
```

## Run

```bash
uv run python -m examples.postgres.run
```
