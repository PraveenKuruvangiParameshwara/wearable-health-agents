package com.wearablehealth.agents;

import com.wearablehealth.agents.config.BackendProperties;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;

/** Java front door: serves the web UI and proxies to the FastAPI health-agents backend. */
@SpringBootApplication
@EnableConfigurationProperties(BackendProperties.class)
public class WearableHealthApplication {
    public static void main(String[] args) {
        SpringApplication.run(WearableHealthApplication.class, args);
    }
}
