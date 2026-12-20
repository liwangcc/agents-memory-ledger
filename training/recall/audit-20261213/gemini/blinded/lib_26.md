# lib_26 (Blinded Audit Material)

## Facts (24)

- **a1**: The main server runs Proxmox and hosts most of the virtual machines. | *KW*: hypervisor, server, virtual machines, VMs, host, main box
- **a2**: The NAS uses ZFS with two mirrored drives and is named bunker. | *KW*: storage, NAS, file server, disks, RAID, backup target
- **a3**: Backups run nightly at 2 a.m. to the NAS, and a weekly copy goes to an offsite cloud bucket. Retention is thirty daily snapshots and twelve monthly ones. Restore tests happen every quarter on a spare VM. A backup does not count until a restore has been tested. | *KW*: backups, snapshots, restore test, disaster recovery, offsite, retention
- **a4**: DNS for the home network runs on a Raspberry Pi with Pi-hole. | *KW*: DNS, ad blocking, network names, domain resolver, small computer, adblock
- **a5**: Home services are reachable only over the VPN; the router opens no ports. | *KW*: remote access, VPN, router, ports, outside access, external access
- **a6**: Every service runs in a container with a fixed version tag, and the latest tag is never used. Updates are applied on the first Sunday of each month after a snapshot. Services that break after an update are rolled back immediately, and the failed version is noted in the changelog. Container images are pulled from the private registry only. | *KW*: containers, image tags, updates, versions, rollback, docker images
- **a7**: Certificates are issued automatically and renew every sixty days. | *KW*: TLS, HTTPS, certs, renewal, expiry, encryption
- **a8**: Nadia lives in the other apartment and helps with the printer when it breaks. | *KW*: housemate, printer, shared, apartment, helper, other unit
- **a9**: Monitoring uses Grafana dashboards fed by a metrics collector on each host. Alerts go to a phone notification and to a chat channel, but only for failures that last more than ten minutes. Disk usage above 85 percent triggers a warning, and above 95 percent triggers a page. Dashboards are reviewed on the first weekend of each month. | *KW*: monitoring, alerts, dashboards, metrics, warnings, disk space
- **a10**: Theo helps with network setup, and he is on call only on weekends. | *KW*: network help, friend, networking, weekend help, support, helper
- **a11**: Power for the server rack goes through a battery backup that lasts about twenty minutes. | *KW*: power, battery backup, outage, electricity, rack, blackout
- **a12**: The server room is the cupboard under the stairs, which stays below 27 degrees. | *KW*: room, temperature, cooling, heat, location, ventilation
- **a13**: Public domains point to the home IP through a dynamic DNS record that updates every fifteen minutes. If the IP changes, the old record stays cached for an hour. Certificates for public domains are issued through the DNS challenge. Never publish internal hostnames in public DNS. | *KW*: dynamic IP, domain, hostnames, public DNS, record update, IP address
- **a14**: Passwords are kept in a self-hosted password manager, never in config files. | *KW*: secrets, credentials, login info, config files, vault, secure storage
- **a15**: The media server is a mini PC in the living room, streaming to the TV. | *KW*: media, streaming, TV, living room, movies, entertainment
- **a16**: New devices join the home network on the IoT VLAN, which cannot reach the main network. Smart plugs and cameras go there by default. Guest devices use a separate Wi-Fi network with a time limit. Anything that needs access to the NAS must be added by hand to the firewall rules. | *KW*: VLAN, IoT, network segments, guest wifi, firewall, smart devices
- **a17**: The server's electricity costs are split evenly between me and Nadia. | *KW*: electricity cost, split, bills, shared costs, power bill, expenses
- **a18**: The hardware inventory lives in a spreadsheet with serial numbers, warranty dates, and purchase prices. Drives older than five years are replaced preemptively. Failed drives are wiped before disposal, and the NAS keeps a spare disk on the shelf. Warranty claims go through the vendor portal. | *KW*: inventory, hardware, drives, warranty, replacement, spare parts
- **a19**: New VMs need a description, owner tag, and backup policy before going live. | *KW*: new VMs, tagging, labels, owners, virtual machine rules, launch checklist
- **a20**: I update the DNS blocklists once a month, after the Pi's weekly report. | *KW*: blocklist, ad lists, filters, monthly update, adblock lists, maintenance
- **a21**: The lab rule is that I do not experiment on the main server during working hours; I use the test VM instead. Changes to the router are scheduled for Saturday mornings. Before any experiment, I write a rollback plan in the notes. If an experiment causes an outage, I post in the household chat within fifteen minutes. | *KW*: experiments, testing, change windows, rollback plan, outage, maintenance window
- **a22**: Guest Wi-Fi access details are updated every quarter and posted on the fridge whiteboard. | *KW*: guest access, credentials update, whiteboard, household notice, guest network, rotation
- **a23**: Old laptops are used as spare test machines and are wiped every six months. | *KW*: old laptops, spare machines, test hardware, wipe, reuse, devices
- **a24**: Every service has a documented owner, and the owner decides when it is retired. Retired services are archived for ninety days before deletion. Shutdowns are announced in the household chat one week in advance. Anyone who depends on a service must export their data first. | *KW*: retirement, decommission, service owner, shutdown, archive, deletion

## Messages (36)

- **[0]**: What runs on the main server?
- **[1]**: How is the NAS set up?
- **[2]**: How often do backups run?
- **[3]**: What handles DNS for the house?
- **[4]**: How do I get in from outside?
- **[5]**: How often are containers updated?
- **[6]**: When do certificates renew?
- **[7]**: How long can the rack run during a power cut?
- **[8]**: Where are passwords stored?
- **[9]**: What's the temperature limit for the server room?
- **[10]**: Who helps with network setup, and who splits the power bill?
- **[11]**: Before a new VM goes live, what's needed, and where is the hardware list?
- **[12]**: What's the rule for IoT devices and guest Wi-Fi?
- **[13]**: How do I monitor disks, and what about the media server?
- **[14]**: Why can't I reach my dashboard from my phone when I'm away from home?
- **[15]**: A drive is starting to make clicking noises. What should I do?
- **[16]**: I want to remove an old service. What's the process?
- **[17]**: I'm planning a risky config change. Where should I test it?
- **[18]**: Set up a new container for a notes app with a fixed version.
- **[19]**: Write a restore test plan for the backups.
- **[20]**: Add a new smart plug to the network.
- **[21]**: Update the ad blocking lists for this month.
- **[22]**: Tell Nadia the printer is fixed and remind her about the bill split.
- **[23]**: Order a replacement drive under warranty.
- **[24]**: What's the server's IP address?
- **[25]**: How many cores does the mini PC have?
- **[26]**: Which movie did Theo watch last night?
- **[27]**: What's Nadia's favorite coffee?
- **[28]**: What's the internet speed from my ISP?
- **[29]**: When is the next homelab meetup?
- **[30]**: Hey Theo!
- **[31]**: Thanks, sounds good.
- **[32]**: Morning, Nadia.
- **[33]**: Got it, I'll check the logs.
- **[34]**: Theo's network setup is clean, nice job.
- **[35]**: Have a good weekend, all.
