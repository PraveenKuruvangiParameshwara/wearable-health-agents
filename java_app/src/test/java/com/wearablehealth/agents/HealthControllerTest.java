package com.wearablehealth.agents;

import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.wearablehealth.agents.client.HealthApiClient;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.web.client.ResourceAccessException;

@SpringBootTest
@AutoConfigureMockMvc
class HealthControllerTest {
    @Autowired MockMvc mvc;
    @Autowired ObjectMapper json;
    @MockBean HealthApiClient api;

    @Test
    void usersPassThrough() throws Exception {
        when(api.users()).thenReturn(json.readTree("{\"users\":[\"user_001\"]}"));
        mvc.perform(get("/api/users")).andExpect(status().isOk()).andExpect(jsonPath("$.users[0]").value("user_001"));
    }

    @Test
    void forecastDefaultsHorizonTo7() throws Exception {
        when(api.forecast("user_001", "steps", 7)).thenReturn(json.readTree("{\"best_method\":\"naive\",\"forecast\":[1]}"));
        mvc.perform(post("/api/forecast").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"userId\":\"user_001\",\"metric\":\"steps\"}"))
                .andExpect(status().isOk()).andExpect(jsonPath("$.best_method").value("naive"));
    }

    @Test
    void unsupportedMetricIs400() throws Exception {
        mvc.perform(post("/api/forecast").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"userId\":\"u\",\"metric\":\"bogus\"}"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void blankChatMessageIs400() throws Exception {
        mvc.perform(post("/api/chat").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"userId\":\"u\",\"message\":\"\"}"))
                .andExpect(status().isBadRequest());
    }

    @Test
    void backendDownIs502() throws Exception {
        when(api.chat(anyString(), anyString())).thenThrow(new ResourceAccessException("refused"));
        mvc.perform(post("/api/chat").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"userId\":\"u\",\"message\":\"hi\"}"))
                .andExpect(status().isBadGateway()).andExpect(jsonPath("$.error").exists());
    }

    @Test
    void servesDashboard() throws Exception {
        mvc.perform(get("/")).andExpect(status().isOk());
    }
}
