package com.presenceiq;

import org.junit.jupiter.api.Test;
import org.springframework.security.core.userdetails.UsernameNotFoundException;
import static org.junit.jupiter.api.Assertions.*;

class TestAccountsTest {
    private final SecurityConfig config = new SecurityConfig();
    private final String secret = "TestSecretOnlyForUnitTests00000";
    @Test
    void accountsDisabledByDefault() {
        var users=config.users("admin",secret,"reviewer",secret+"2","vision-ingest",secret+"3",false);
        assertThrows(UsernameNotFoundException.class,()->users.loadUserByUsername("demo-admin"));
        assertThrows(UsernameNotFoundException.class,()->users.loadUserByUsername("demo-reviewer"));
    }
    @Test
    void enabledAccountsHaveExpectedRoleBoundary() {
        var users=config.users("admin",secret,"reviewer",secret+"2","vision-ingest",secret+"3",true);
        var admin=users.loadUserByUsername("demo-admin");
        var reviewer=users.loadUserByUsername("demo-reviewer");
        assertEquals("{noop}PresenceIQ-Admin-Test!",admin.getPassword());
        assertEquals("{noop}PresenceIQ-Review-Test!",reviewer.getPassword());
        assertTrue(admin.getAuthorities().stream().anyMatch(a->a.getAuthority().equals("ROLE_ADMIN")));
        assertFalse(reviewer.getAuthorities().stream().anyMatch(a->a.getAuthority().equals("ROLE_ADMIN")));
    }
}
