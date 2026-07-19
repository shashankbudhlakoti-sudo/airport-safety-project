"use client"

import { useState, useEffect, useRef, useCallback } from 'react';
import { Notification } from '@/lib/types';

// Derive ws:// URL from the same host/port as the REST API base URL
const WS_URL = 'ws://localhost:8000/ws/notifications';

const RECONNECT_DELAY_MS = 3000;

// --- Persistence config ---
const STORAGE_KEY = 'notifications-cache';
const PERSIST_WINDOW_MS = 12 * 60 * 60 * 1000; // 12 hours

// Each stored entry wraps a Notification with the wall-clock time it was
// actually received (savedAt), separate from the notification's own
// `timestamp` field (which describes when the underlying event happened,
// not when we cached it). Filtering on savedAt is what makes the 12-hour
// window reliable regardless of how `timestamp` is formatted.
type StoredNotification = {
  notification: Notification;
  savedAt: number;
};

function loadFromStorage(): Notification[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];

    const parsed: StoredNotification[] = JSON.parse(raw);
    const cutoff = Date.now() - PERSIST_WINDOW_MS;

    // Drop anything older than 12 hours
    const fresh = parsed.filter(entry => entry.savedAt >= cutoff);

    // If we dropped anything, immediately rewrite the trimmed list back
    if (fresh.length !== parsed.length) {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(fresh));
    }

    return fresh.map(entry => entry.notification);
  } catch (err) {
    console.error('[notifications] Failed to load from localStorage:', err);
    return [];
  }
}

function saveToStorage(notifications: Notification[]) {
  if (typeof window === 'undefined') return;
  try {
    const cutoff = Date.now() - PERSIST_WINDOW_MS;

    // Preserve original savedAt for notifications that already existed in
    // storage, so their 12-hour clock doesn't reset on every save.
    let previous: StoredNotification[] = [];
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (raw) previous = JSON.parse(raw);
    } catch {
      previous = [];
    }
    const previousSavedAt = new Map(previous.map(entry => [entry.notification.id, entry.savedAt]));

    const toStore: StoredNotification[] = notifications
      .map(notification => ({
        notification,
        savedAt: previousSavedAt.get(notification.id) ?? Date.now(),
      }))
      .filter(entry => entry.savedAt >= cutoff);

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(toStore));
  } catch (err) {
    console.error('[notifications] Failed to save to localStorage:', err);
  }
}

export function useNotifications() {
  const [notifications, setNotifications] = useState<Notification[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const hasHydratedRef = useRef(false);

  // Load any persisted (still-within-12h) notifications once, on mount.
  // Done in an effect (not the useState initializer) to avoid SSR/client
  // hydration mismatches, since localStorage isn't available server-side.
  useEffect(() => {
    const stored = loadFromStorage();
    if (stored.length > 0) {
      setNotifications(stored);
    }
    hasHydratedRef.current = true;
  }, []);

  // Persist to localStorage whenever the notifications list changes -
  // but only after the initial hydration read above has happened, so we
  // don't immediately overwrite storage with an empty array on first render.
  useEffect(() => {
    if (!hasHydratedRef.current) return;
    saveToStorage(notifications);
  }, [notifications]);

  const addNotification = useCallback((notification: Omit<Notification, 'id' | 'read'>) => {
    const newNotification: Notification = {
      ...notification,
      id: `notif-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`,
      read: false,
    };
    setNotifications(prev => [newNotification, ...prev]);
  }, []);

  const clearNotification = (id: string) => {
    setNotifications(prev => prev.filter(notification => notification.id !== id));
  };

  const markAsRead = (id: string) => {
    setNotifications(prev =>
      prev.map(notification =>
        notification.id === id ? { ...notification, read: true } : notification
      )
    );
  };

  const markAllAsRead = () => {
    setNotifications(prev => prev.map(notification => ({ ...notification, read: true })));
  };

  useEffect(() => {
    let isUnmounted = false;

    const connect = () => {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        console.log('[notifications] WebSocket connected');
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);

          // Backend (AttendanceProcessor) sends:
          // { type: 'attendance_event', event: 'entry'|'exit'|'presence_check',
          //   username, user_id, time, date, detection_method, similarity }
          if (data.type === 'attendance_event') {
            const eventLabel =
              data.event === 'entry' ? 'Entry' :
              data.event === 'exit' ? 'Exit' :
              'Presence Check';

            addNotification({
              type: data.event === 'exit' ? 'warning' : 'success',
              title: `Attendance: ${eventLabel}`,
              message: `${data.username} — ${eventLabel.toLowerCase()} recorded at ${data.time} (${data.detection_method}, ${Math.round((data.similarity ?? 0) * 100)}% match)`,
              timestamp: data.date && data.time ? `${data.date}T${data.time}` : new Date().toISOString(),
            });
            return;
          }

          // Generic fallback shape:
          // { type: 'alert'|'warning'|'info'|'success'|'error',
          //   title, message, link?, imageUrl? }
          addNotification({
            type: data.type ?? 'info',
            title: data.title ?? 'Notification',
            message: data.message ?? '',
            link: data.link,
            imageUrl: data.imageUrl,
            timestamp: data.timestamp ?? new Date().toISOString(),
          });
        } catch (err) {
          console.error('[notifications] Failed to parse WS message:', err, event.data);
        }
      };

      ws.onerror = (err) => {
        console.error('[notifications] WebSocket error:', err);
      };

      ws.onclose = () => {
        console.warn('[notifications] WebSocket closed, retrying...');
        if (!isUnmounted) {
          reconnectTimerRef.current = setTimeout(connect, RECONNECT_DELAY_MS);
        }
      };
    };

    connect();

    return () => {
      isUnmounted = true;
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      wsRef.current?.close();
    };
  }, [addNotification]);

  return {
    notifications,
    clearNotification,
    markAsRead,
    markAllAsRead,
    addNotification,
  };
}