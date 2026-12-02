package com.presenceiq;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ExactReplayWindowTest {
    @Test void originalVideoWindowCounts() {
        int[] counts=new int[5];
        for(int f=0; f<32763; f+=3)
            counts[PresenceService.windowForSeconds(f/25.0,1310.52)]++;
        assertArrayEquals(new int[]{2185,2184,2184,2184,2184},counts);
    }
    @Test void fractionalBoundary() {
        assertEquals(0,PresenceService.windowForSeconds(262.08,1310.52));
        assertEquals(1,PresenceService.windowForSeconds(262.20,1310.52));
    }
}
