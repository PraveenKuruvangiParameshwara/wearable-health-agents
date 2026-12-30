package com.wearablehealth.agents.client;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.Map;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

/** Thin typed-by-intent client for the FastAPI /api/v1 endpoints. Responses pass through as JSON. */
@Component
public class HealthApiClient {
    private final RestClient http;

    public HealthApiClient(RestClient backendRestClient) {
        this.http = backendRestClient;
    }

    public JsonNode status() {
        return http.get().uri("/").retrieve().body(JsonNode.class);
    }

    public JsonNode users() {
        return http.get().uri("/api/v1/users").retrieve().body(JsonNode.class);
    }

    public JsonNode readiness(String userId) {
        return http.get().uri("/api/v1/users/{id}/readiness", userId).retrieve().body(JsonNode.class);
    }

    public JsonNode forecast(String userId, String metric, int horizon) {
        return post("/api/v1/forecast", Map.of("user_id", userId, "metric", metric, "horizon", horizon));
    }

    public JsonNode chat(String userId, String message) {
        return post("/api/v1/chat", Map.of("user_id", userId, "message", message));
    }

    public JsonNode rag(String userId, String query, int topK) {
        return post("/api/v1/rag/query", Map.of("user_id", userId, "query", query, "top_k", topK));
    }

    private JsonNode post(String path, Object body) {
        return http.post().uri(path).body(body).retrieve().body(JsonNode.class);
    }
}
