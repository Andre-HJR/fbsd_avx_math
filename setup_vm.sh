#!/bin/sh
# Run this ON the FreeBSD VM (via console or SSH) to set up SSH access
# Then you can test the avx_math kernel module

# Set root password
echo "Setting root password to: fbsd"
echo "fbsd" | pw usermod root -h 0

# Enable root SSH login with password
sed -i '' 's/^#PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config
sed -i '' 's/^PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config

# Restart SSH
service sshd restart

echo "SSH setup complete. Login with: ssh -p 10022 root@localhost (password: fbsd)"
