"""Example finance Pydantic models using standard `pydantic.Field`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Customer(BaseModel):
    """Customer record from the `customers` table."""

    __table__ = "customers"

    id: int = Field(title="id", description="Unique customer identifier.")
    full_name: str = Field(title="full_name", description="Customer's full name.")
    email: str = Field(title="email", description="Unique customer email address.")
    country: str = Field(title="country", description="Two-letter ISO country code.")
    segment: Literal["retail", "affluent", "business"] = Field(
        title="segment",
        description="Customer tier: retail, affluent, or business.",
    )
    credit_score: int = Field(
        title="credit_score",
        description="Credit score between 300 and 850.",
        ge=300,
        le=850,
    )
    created_at: str = Field(
        title="created_at",
        description="ISO-8601 timestamp when the customer profile was created.",
    )


class Account(BaseModel):
    """Financial account record from the `accounts` table."""

    __table__ = "accounts"

    id: int = Field(title="id", description="Unique account identifier.")
    customer_id: int = Field(
        title="customer_id",
        description="Identifier of the owning customer.",
    )
    account_number: str = Field(
        title="account_number",
        description="Unique human-readable account number.",
    )
    account_type: Literal["checking", "savings", "credit", "investment"] = Field(
        title="account_type",
        description="Account kind: checking, savings, credit, or investment.",
    )
    currency: str = Field(
        title="currency",
        description="Three-letter ISO currency code.",
        default="USD",
    )
    balance: float = Field(
        title="balance",
        description="Current account balance (negative for credit balances owed).",
    )
    status: Literal["active", "frozen", "closed"] = Field(
        title="status",
        description="Lifecycle status of the account.",
    )
    opened_at: str = Field(
        title="opened_at",
        description="ISO date when the account was opened.",
    )


class Transaction(BaseModel):
    """Account transaction record from the `transactions` table."""

    __table__ = "transactions"

    id: int = Field(title="id", description="Unique transaction identifier.")
    account_id: int = Field(
        title="account_id",
        description="Identifier of the account the transaction belongs to.",
    )
    merchant_id: int | None = Field(
        title="merchant_id",
        description="Optional merchant identifier (null for internal transfers).",
        default=None,
    )
    category_id: int = Field(
        title="category_id",
        description="Identifier of the transaction category.",
    )
    amount: float = Field(
        title="amount",
        description="Transaction amount in the specified currency.",
    )
    currency: str = Field(
        title="currency",
        description="Three-letter ISO currency code.",
        default="USD",
    )
    direction: Literal["debit", "credit"] = Field(
        title="direction",
        description="Flow direction: debit (outflow) or credit (inflow).",
    )
    status: Literal["posted", "pending", "reversed"] = Field(
        title="status",
        description="Settlement status of the transaction.",
    )
    description: str = Field(
        title="description",
        description="Short human-readable transaction description.",
    )
    occurred_at: str = Field(
        title="occurred_at",
        description="ISO-8601 timestamp when the transaction occurred.",
    )


class Loan(BaseModel):
    """Loan record from the `loans` table."""

    __table__ = "loans"

    id: int = Field(title="id", description="Unique loan identifier.")
    customer_id: int = Field(
        title="customer_id",
        description="Identifier of the borrowing customer.",
    )
    account_id: int = Field(
        title="account_id",
        description="Identifier of the linked primary account.",
    )
    loan_type: Literal["mortgage", "auto", "personal", "business"] = Field(
        title="loan_type",
        description="Loan product type: mortgage, auto, personal, or business.",
    )
    principal: float = Field(
        title="principal",
        description="Original principal amount borrowed.",
    )
    interest_rate: float = Field(
        title="interest_rate",
        description="Annual interest rate as a percentage.",
    )
    term_months: int = Field(
        title="term_months",
        description="Total loan duration in months.",
    )
    status: Literal["active", "paid_off", "delinquent"] = Field(
        title="status",
        description="Repayment status of the loan.",
    )
    originated_at: str = Field(
        title="originated_at",
        description="ISO date when the loan was originated.",
    )


class Security(BaseModel):
    """Tradable security record from the `securities` table."""

    __table__ = "securities"

    id: int = Field(title="id", description="Unique security identifier.")
    ticker: str = Field(
        title="ticker",
        description="Unique exchange ticker symbol.",
    )
    name: str = Field(
        title="name",
        description="Full name of the security or fund.",
    )
    asset_class: Literal["equity", "etf", "bond", "cash"] = Field(
        title="asset_class",
        description="Asset class: equity, etf, bond, or cash.",
    )
    sector: str = Field(
        title="sector",
        description="Market sector or fixed-income category.",
    )
    last_price: float = Field(
        title="last_price",
        description="Most recent quoted price per unit.",
    )
    currency: str = Field(
        title="currency",
        description="Three-letter ISO currency code.",
        default="USD",
    )
