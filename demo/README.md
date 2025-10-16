# PaiiGen Real-Time Virtual Being Demo

The real-time virtual being demo is powered by Node.js. It takes the user's voice (questions) as input, and the virtual being responds instantly through our backend service. Two interaction modes are available:

- ```Manual```: Hold the button while speaking or asking questions.
- ```VAD```: Engage in direct conversation, similar to chatting with a friend.

## 1. Initial Setup

Please follow the steps below to install the required packages.

### 1.1 Install nvm on your local computer

First of all, download the installation script using curl.

```
wget -qO- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
```

Please check if the following lines are in your ```~/.bashrc``` , ```~/.bash_profile```. If not, add the following lines to your profile file (~/.bash_profile, ~/.zshrc, ~/.profile, or ~/.bashrc)

```
export NVM_DIR="$([ -z "${XDG_CONFIG_HOME-}" ] && printf %s "${HOME}/.nvm" || printf %s "${XDG_CONFIG_HOME}/nvm")"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
```

Then, restart your terminal or source your profile file

```
source ~/.bashrc  # or source ~/.zshrc, depending on your shell
```

To verify that the installation is successful, run the command below.

```
nvm --version
```

### 1.2 install node.js

Run the following commands to install Node.js

```
nvm install 20
nvm use 20
node --version  # verify installation
```

## 2. Launch the demo

Before starting the demo, please prepare a config file located at ```live_talking/demo/.env```.
It specifies the OpenAI Real-Time API and local relay service, APIs of our VB service (in this case, the relay and VB services are deployed at Colovore 232).

~~~
REACT_APP_OPENAI_API_KEY=<Your OpenAI API Key>
REACT_APP_LOCAL_RELAY_SERVER_URL=ws://172.20.2.232:3000
REACT_APP_VIRTUAL_SERVER_URL=ws://172.20.2.232:8082/stream_audio
REACT_APP_RTC_URL=http://172.20.2.232:1985/rtc/v1/whep/?app=live&stream=livestream
~~~

To start the demo, please go to ```demo``` directory, and run the following commands:

~~~
cd live_talking/demo
npm i
PORT=3000 npm start
~~~

The demo uses the port ```3000``` by default. The web URL is given below:

~~~
http://localhost:3000
~~~

Please use google chrome to open it.

## 3. Run the demo on the server

To run this webapp on a server (e.g. Colovore 232), we first need to get third-party verified SSL certificates specific to the server. After that, we should add the following lines in ```.env``` file.

```bash
HTTPS=true
SSL_CRT_FILE=/etc/ssl/server/server.crt # path to SSL certificate
SSL_KEY_FILE=/etc/ssl/server/server.key # path to SSL key
```

To luanch the demo on the server, we run the following command

```bash
cd live_talking/demo
PORT=8443 npm start
```

The demo URL is ```https://<your_server_ip>:8443``` (accessed from local browser)

### TODO
According to our tests, if we only use the ```self-signed SSL certificates```, then the media player will not work properly (although the text response from OpenAI can be displayed properly). 

#### Possible solutions to this

1. Apply for third-party-verified SSL certificates
2. Modify the VB service and SRS config files, such that input audio stream (via WSS) and output media stream (vis SRS) can be transmitted via https protocol.
