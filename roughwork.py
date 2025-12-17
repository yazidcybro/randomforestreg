import psutil


total_ram_bytes = psutil.virtual_memory().total
total_ram_mb = total_ram_bytes // (1024 * 1024)

print(total_ram_mb)