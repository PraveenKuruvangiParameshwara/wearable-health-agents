package com.wearablehealth.agents.web;

import java.util.Map;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.client.HttpStatusCodeException;
import org.springframework.web.client.ResourceAccessException;

/** Turns backend/validation failures into small JSON errors the UI can show. */
@RestControllerAdvice
public class ApiExceptionHandler {
    @ExceptionHandler(HttpStatusCodeException.class)
    ResponseEntity<Map<String, String>> upstream(HttpStatusCodeException e) {
        return ResponseEntity.status(e.getStatusCode())
                .body(Map.of("error", "backend returned " + e.getStatusCode().value(), "detail", e.getResponseBodyAsString()));
    }

    @ExceptionHandler(ResourceAccessException.class)
    ResponseEntity<Map<String, String>> unreachable(ResourceAccessException e) {
        return ResponseEntity.status(HttpStatus.BAD_GATEWAY)
                .body(Map.of("error", "FastAPI backend unreachable", "detail", "Start it with: python main.py api"));
    }

    @ExceptionHandler({MethodArgumentNotValidException.class, IllegalArgumentException.class})
    ResponseEntity<Map<String, String>> invalid(Exception e) {
        return ResponseEntity.badRequest().body(Map.of("error", "invalid request", "detail", String.valueOf(e.getMessage())));
    }
}
