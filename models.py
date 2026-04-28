import torch

####################################################################################################################################
############################################################## SET-UP ##############################################################
####################################################################################################################################
device = torch.device("cpu")
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    print("CUDA AVAILABLE")
else:
    print("ONLY CPU AVAILABLE")
print()
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################

####################################################################################################################################
########################################################## ARCHITECTURES ###########################################################
####################################################################################################################################
class RNNLight(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1, bidirectional=False):
        super(RNNLight, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.encoder = torch.nn.Embedding(input_size, hidden_size)
                                #input_size, hidden_size, n_layers
        self.rnn = torch.nn.RNN(hidden_size, hidden_size, n_layers, bidirectional=bidirectional, batch_first=True)
        self.dropout = torch.nn.Dropout(0.1)
        self.decoder = torch.nn.Linear(self.num_directions * hidden_size, output_size)
    def forward(self, input, hidden):
        # input: (batch_size, seq_len)
        embedded = self.encoder(input)  # (batch_size, seq_len, hidden_size)
        output, hidden = self.rnn(embedded, hidden)  # output: (batch_size, seq_len, num_directions * hidden_size)
        output = self.dropout(output)
        output = self.decoder(output)  # (batch_size, seq_len, output_size)
        return output, hidden
    def init_hidden(self, batch_size):
        return torch.zeros(self.num_directions * self.n_layers, batch_size, self.hidden_size, device=device)
    def init_hidden_random(self, batch_size):
        return torch.rand(self.num_directions * self.n_layers, batch_size, self.hidden_size, device=device)
##################################################################
##################################################################
class RNN(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1):
        super(RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.encoder = torch.nn.Embedding(input_size, hidden_size)
                                #input_size, hidden_size, n_layers, nonLinearity
        self.rnn = torch.nn.RNN(hidden_size, hidden_size, n_layers, "tanh", batch_first=True)
        self.dropout = torch.nn.Dropout(0.1)
        self.decoder = torch.nn.Linear(hidden_size, output_size)
    def forward(self, input, hidden):
        # input: (batch_size, seq_len)
        embedded = self.encoder(input)  # (batch_size, seq_len, hidden_size)
        output, hidden = self.rnn(embedded, hidden)  # output: (batch_size, seq_len, hidden_size)
        output = self.dropout(output)
        output = self.decoder(output)  # (batch_size, seq_len, output_size)
        return output, hidden
    def init_hidden(self, batch_size):
        return torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
    def init_hidden_random(self, batch_size):
        return torch.rand(self.n_layers, batch_size, self.hidden_size, device=device)
##################################################################
##################################################################
class GRU(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1):
        super(GRU, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.encoder = torch.nn.Embedding(input_size, hidden_size)
                                #input_size, hidden_size, n_layers
        self.gru = torch.nn.GRU(hidden_size, hidden_size, n_layers, batch_first=True)
        self.dropout = torch.nn.Dropout(0.1)
        self.decoder = torch.nn.Linear(hidden_size, output_size)
    def forward(self, input, hidden):
        input = input.long()  # Convert in LongTensor
        input = self.encoder(input)  # (batch_size, seq_length) -> (batch_size, seq_length, hidden_size)
        output, hidden = self.gru(input, hidden)  # (seq_length, batch_size, hidden_size)
        output = self.dropout(output)
        output = self.decoder(output)  # (batch_size, output_size)
        return output, hidden
    def init_hidden(self, batch_size):
        return torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device)
    def init_hidden_random(self, batch_size):
        return torch.rand(self.n_layers, batch_size, self.hidden_size, device=device)
################################################################## 
##################################################################
class LSTM(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1):
        super(LSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.n_layers = n_layers
        self.encoder = torch.nn.Embedding(input_size, hidden_size)
                                #  input_size, hidden_size, n_layers
        self.lstm = torch.nn.LSTM(hidden_size, hidden_size, n_layers, batch_first=True)
        self.dropout = torch.nn.Dropout(0.1)
        self.decoder = torch.nn.Linear(hidden_size, output_size)
    def forward(self, input, hidden):
        input = self.encoder(input)  # (batch_size, seq_length) -> (batch_size, seq_length, hidden_size)
        output, hidden = self.lstm(input)
        output = self.dropout(output)
        output = self.decoder(output)
        return output, hidden
    def init_hidden(self, batch_size):
        return (torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device),
                torch.zeros(self.n_layers, batch_size, self.hidden_size, device=device))
    def init_hidden_random(self, batch_size):
        return (torch.rand(self.n_layers, batch_size, self.hidden_size, device=device),
                torch.rand(self.n_layers, batch_size, self.hidden_size, device=device))
####################################################################################################################################
####################################################################################################################################
####################################################################################################################################