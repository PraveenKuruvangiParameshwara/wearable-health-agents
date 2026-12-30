package com.wearablehealth.agents.config;

import java.time.Duration;
import org.springframework.boot.context.properties.ConfigurationProperties;

/** Where the FastAPI backend lives. Override with WHA_BACKEND_BASE_URL. */
@ConfigurationProperties(prefix = "wha.backend")
public record BackendProperties(String baseUrl, Duration connectTimeout, Duration readTimeout) {
    public BackendProperties {
        if (baseUrl == null || baseUrl.isBlank()) baseUrl = "http://localhost:8000";
        if (connectTimeout == null) connectTimeout = Duration.ofSeconds(3);
        if (readTimeout == null) readTimeout = Duration.ofSeconds(120); // forecasts can take a while
    }
}
