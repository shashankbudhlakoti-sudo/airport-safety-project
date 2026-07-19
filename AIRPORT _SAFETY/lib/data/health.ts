// Real health status - fetches from the FastAPI backend health endpoint

import { HealthStatus } from '@/lib/types';

export const getHealthStatus = async (): Promise<HealthStatus> => {
  const response = await fetch('http://localhost:8000/api/v1/health');
  if (!response.ok) {
    throw new Error(`Error fetching health status: ${response.status}`);
  }
  const data = await response.json();
  return data as HealthStatus;
};