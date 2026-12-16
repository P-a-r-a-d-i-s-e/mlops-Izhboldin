from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ContractType = Literal["month-to-month", "one_year", "two_year"]
InternetService = Literal["fiber", "dsl", "none"]
PaymentMethod = Literal["electronic_check", "mailed_check", "bank_transfer", "credit_card"]

EXAMPLE_CUSTOMER = {
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


class Customer(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_CUSTOMER})

    customer_id: Optional[str] = Field(
        None, description="ID клиента для стабильной канареечной маршрутизации"
    )
    tenure_months: int = Field(..., ge=0, le=200, description="Стаж клиента в месяцах")
    monthly_charges: float = Field(..., ge=0, le=1000, description="Ежемесячный платёж")
    total_charges: Optional[float] = Field(None, ge=0, description="Общая сумма начислений")
    contract_type: ContractType
    internet_service: InternetService
    payment_method: PaymentMethod
    num_support_calls: int = Field(..., ge=0, le=100, description="Число обращений в поддержку")
    has_tech_support: int = Field(..., ge=0, le=1, description="Подключена ли техподдержка (0 или 1)")
    is_senior: int = Field(..., ge=0, le=1, description="Пенсионный статус (0 или 1)")
    avg_monthly_gb: float = Field(..., ge=0, le=5000, description="Средний трафик в месяц, ГБ")


class BatchRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"items": [EXAMPLE_CUSTOMER]}})

    items: list[Customer] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    churn_probability: float
    churn: int
    threshold: float
    model_version: str
    model_variant: str = "champion"


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    canary_loaded: bool = False
    canary_share: float = 0.0
    canary_version: str = "not-loaded"


class ReadyResponse(BaseModel):
    status: str
    model_version: str


class ReloadResponse(BaseModel):
    status: str
    source: str
    model_version: str


class CanaryConfigRequest(BaseModel):
    share: float = Field(..., ge=0.0, le=1.0, description="Доля трафика для канареечной модели (0..1)")


class CanaryConfigResponse(BaseModel):
    canary_share: float
    canary_loaded: bool
    canary_version: str


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class Explanation(BaseModel):
    churn_probability: float
    churn: int
    method: Literal["linear_contribution", "global_importance"]
    top_features: list[FeatureContribution]
    model_version: str
    model_variant: str = "champion"


class ModelInfoResponse(BaseModel):
    service_version: str
    source: str
    name: str
    alias: str
    version: str
    created_at: Optional[str] = None
    run_id: Optional[str] = None
    git_sha: Optional[str] = None
