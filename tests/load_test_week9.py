import asyncio
import time
import statistics
import httpx

URL = "http://127.0.0.1:8000/recommendations/STU0001?top_n=5"
TOTAL_REQUESTS = 50
CONCURRENT_REQUESTS = 50


async def send_request(client, semaphore):
    async with semaphore:
        start = time.perf_counter()
        try:
            response = await client.get(URL)
            latency = (time.perf_counter() - start) * 1000
            return {
                "status": response.status_code,
                "latency_ms": latency
            }
        except Exception as error:
            return {
                "status": "ERROR",
                "latency_ms": None,
                "error": str(error)
            }


async def main():
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)
    limits = httpx.Limits(
        max_connections=CONCURRENT_REQUESTS,
        max_keepalive_connections=CONCURRENT_REQUESTS
    )

    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        start_time = time.perf_counter()

        results = await asyncio.gather(
            *[
                send_request(client, semaphore)
                for _ in range(TOTAL_REQUESTS)
            ]
        )

        total_time = time.perf_counter() - start_time

    successful = [
        result for result in results
        if result["status"] == 200
    ]
    latencies = sorted(
        result["latency_ms"]
        for result in successful
    )

    print("\n===== EduTrack Week 9 Load Test =====")
    print(f"Total requests: {TOTAL_REQUESTS}")
    print(f"Concurrent requests: {CONCURRENT_REQUESTS}")
    print(f"Successful requests: {len(successful)}")
    print(f"Failed requests: {TOTAL_REQUESTS - len(successful)}")
    print(f"Total test duration: {total_time:.3f} seconds")

    if latencies:
        p95_index = max(0, int(len(latencies) * 0.95) - 1)
        print(f"Average latency: {statistics.mean(latencies):.2f} ms")
        print(f"Median latency: {statistics.median(latencies):.2f} ms")
        print(f"P95 latency: {latencies[p95_index]:.2f} ms")
        print(f"Minimum latency: {min(latencies):.2f} ms")
        print(f"Maximum latency: {max(latencies):.2f} ms")

    print(f"Throughput: {len(successful) / total_time:.2f} requests/second")


if __name__ == "__main__":
    asyncio.run(main())
