package com.wearablehealth.agents.web;

import com.fasterxml.jackson.databind.JsonNode;
import com.wearablehealth.agents.client.HealthApiClient;
import jakarta.validation.Valid;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import java.util.Set;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api")
public class HealthController {
    /** Mirrors the metrics FastAPI's /forecast supports. */
    static final Set<String> METRICS =
            Set.of("sleep_score", "readiness_score", "resting_hr_bpm", "hrv_sdnn_ms", "steps");

    private final HealthApiClient api;

    public HealthController(HealthApiClient api) {
        this.api = api;
    }

    public record ForecastBody(@NotBlank String userId, @NotBlank String metric, @Min(1) @Max(30) Integer horizon) {}

    public record ChatBody(@NotBlank String userId, @NotBlank @Size(max = 1000) String message) {}

    public record RagBody(@NotBlank String userId, @NotBlank @Size(max = 1000) String query, @Min(1) @Max(10) Integer topK) {}

    @GetMapping("/status")
    public JsonNode status() {
        return api.status();
    }

    @GetMapping("/users")
    public JsonNode users() {
        return api.users();
    }

    @GetMapping("/users/{userId}/readiness")
    public JsonNode readiness(@PathVariable String userId) {
        return api.readiness(userId);
    }

    @GetMapping("/metrics")
    public Set<String> metrics() {
        return METRICS;
    }

    @PostMapping("/forecast")
    public JsonNode forecast(@Valid @RequestBody ForecastBody b) {
        if (!METRICS.contains(b.metric())) {
            throw new IllegalArgumentException("unsupported metric: " + b.metric());
        }
        return api.forecast(b.userId(), b.metric(), b.horizon() == null ? 7 : b.horizon());
    }

    @PostMapping("/chat")
    public JsonNode chat(@Valid @RequestBody ChatBody b) {
        return api.chat(b.userId(), b.message());
    }

    @PostMapping("/rag")
    public JsonNode rag(@Valid @RequestBody RagBody b) {
        return api.rag(b.userId(), b.query(), b.topK() == null ? 3 : b.topK());
    }
}
