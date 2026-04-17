class GatewayConfig:
    CLIPCOUNT_URL: str = "http://localhost:8001/infer"
    FLORENCE2_URL: str = "http://localhost:8002/infer"
    GDINO_URL: str = "http://localhost:8003/infer"
    REQUEST_TIMEOUT: float = 120.0  # seconds


SERVICE_MAP = {
    "clipcount": GatewayConfig.CLIPCOUNT_URL,
    "florence2": GatewayConfig.FLORENCE2_URL,
    "gdino": GatewayConfig.GDINO_URL,
    "gdino_clip": GatewayConfig.GDINO_URL,
}
