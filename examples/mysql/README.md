# MySQL Example

Uses `superquery`'s internal SQLAlchemy engine (pass a `mysql+pymysql://` URL directly).

## Install

```bash
pip install "superquery[sqlalchemy]" pymysql
```

## Configure

Set `DATABASE_URL` in your environment or `.env`:

```bash
DATABASE_URL=mysql+pymysql://user:password@localhost:3306/finance
```

## Run

```bash
uv run python -m examples.mysql.run
```
